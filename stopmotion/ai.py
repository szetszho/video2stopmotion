"""Optional neural segmentation via ONNX Runtime.

Only imported when the user selects an AI model, so the core pipeline runs
with nothing but OpenCV and NumPy.  Execution providers are tried in order
TensorRT -> CUDA -> CoreML -> CPU.
"""

from __future__ import annotations

import logging
import os
import urllib.request
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "video2stopmotion", "models")
_REMBG = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/"
_PROVIDER_PREFERENCE = ("TensorrtExecutionProvider", "CUDAExecutionProvider",
                        "CoreMLExecutionProvider", "CPUExecutionProvider")


@dataclass(frozen=True)
class ModelSpec:
    url: str
    input_size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]


_IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
_HALF = ((0.5, 0.5, 0.5), (1.0, 1.0, 1.0))

MODELS: dict[str, ModelSpec] = {
    "u2netp": ModelSpec(_REMBG + "u2netp.onnx", 320, *_IMAGENET),
    "u2net": ModelSpec(_REMBG + "u2net.onnx", 320, *_IMAGENET),
    "isnet-general": ModelSpec(_REMBG + "isnet-general-use.onnx", 1024, *_HALF),
    "rmbg-1.4": ModelSpec("https://huggingface.co/briaai/RMBG-1.4/resolve/main/onnx/model.onnx",
                          1024, *_HALF),
}


def is_available() -> bool:
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


def providers() -> list[str]:
    if not is_available():
        return []
    import onnxruntime
    have = onnxruntime.get_available_providers()
    return [p for p in _PROVIDER_PREFERENCE if p in have]


def _fetch(name: str, spec: ModelSpec) -> str:
    os.makedirs(_CACHE_DIR, exist_ok=True)
    path = os.path.join(_CACHE_DIR, f"{name}.onnx")
    if not os.path.exists(path):
        logger.info("Downloading %s model ...", name)
        partial = f"{path}.{os.getpid()}.part"  # two processes may download at once
        try:
            urllib.request.urlretrieve(spec.url, partial)
        except Exception as exc:
            raise RuntimeError(f"Could not download the '{name}' model from {spec.url}: {exc}") from exc
        os.replace(partial, path)  # never leave a truncated file under the final name
    return path


class Segmenter:
    """Salient-object segmentation of a single image."""

    def __init__(self, model: str = "u2netp"):
        if model not in MODELS:
            raise ValueError(f"Unknown model {model!r}. Available: {sorted(MODELS)}")
        if not is_available():
            raise RuntimeError("AI segmentation needs onnxruntime: pip install onnxruntime "
                               "(or onnxruntime-gpu on NVIDIA).")
        import onnxruntime
        self.model = model
        self.spec = MODELS[model]
        self.session = onnxruntime.InferenceSession(_fetch(model, self.spec),
                                                    providers=providers())
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, image_bgr: np.ndarray) -> np.ndarray:
        """Return a soft foreground mask (uint8, same size as the input)."""
        h, w = image_bgr.shape[:2]
        size = self.spec.input_size
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        x = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        x = (x - np.float32(self.spec.mean)) / np.float32(self.spec.std)
        out = self.session.run(None, {self.input_name: x.transpose(2, 0, 1)[None]})[0]
        mask = np.squeeze(out).astype(np.float32)
        low, high = float(mask.min()), float(mask.max())
        mask = (mask - low) / (high - low) if high - low > 1e-6 else np.zeros_like(mask)
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
        return (mask * 255).astype(np.uint8)


@lru_cache(maxsize=2)
def load_segmenter(model: str) -> Segmenter:
    """Shared across sessions, so each model is loaded into memory once."""
    return Segmenter(model)
