"""Web UI for stop-motion composites.

    python app.py

Upload a clip, trim to the action, press Generate.  After that every control
under "Refine" updates the picture live, because the expensive work
(alignment, tracking, backdrop) is done once and cached in the session.
"""

from __future__ import annotations

import time

import cv2
import gradio as gr
import numpy as np

from stopmotion import SegmentOptions, Session, ai, load_clip, probe
from stopmotion.align import METHODS as ALIGN_METHODS

FILMSTRIP_SIZE = 24
SELECTED_COLOUR = (60, 200, 60)  # BGR border on chosen poses
CLASSICAL, AI = "Background subtraction", "AI model"
DEFAULTS = SegmentOptions()


def _rgb(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _options(method, ai_model, threshold, morph_size, dilate, erode, feather, min_object) -> SegmentOptions:
    return SegmentOptions(
        method="ai" if method == AI else "classical", ai_model=ai_model,
        threshold=int(threshold), morph_size=int(morph_size) | 1, dilate=int(dilate),
        erode=int(erode), feather=int(feather), min_object_pct=float(min_object))


def _filmstrip_frames(session: Session, keyframes: list[int]) -> list[int]:
    """Frames offered in the pose picker: an even sample plus anything chosen."""
    n = len(session.clip)
    sample = np.linspace(0, n - 1, min(n, FILMSTRIP_SIZE)).round().astype(int).tolist()
    return sorted(set(sample) | set(keyframes))


def _filmstrip(session: Session, keyframes: list[int]) -> list[tuple[np.ndarray, str]]:
    chosen = set(keyframes)
    items = []
    for i in _filmstrip_frames(session, keyframes):
        thumb = session.thumbnail(i, 120)
        colour = SELECTED_COLOUR if i in chosen else (40, 40, 40)
        thumb = cv2.copyMakeBorder(thumb, 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=colour)
        mark = "✓ " if i in chosen else ""
        items.append((_rgb(thumb), f"{mark}{i} · {session.clip.times[i]:.2f}s"))
    return items


def _render(session: Session, keyframes: list[int], options: SegmentOptions,
            spacing: float, opacity: float, shadow: bool) -> tuple[np.ndarray, str]:
    started = time.perf_counter()
    try:
        image = session.render(keyframes, options, spacing=float(spacing),
                               opacity=float(opacity), shadow=bool(shadow))
        missing = [i for i in keyframes if session.layer(i, options) is None]
    except RuntimeError as exc:  # e.g. onnxruntime missing or model download failed
        raise gr.Error(str(exc)) from exc
    note = f"**{len(keyframes) - len(missing)} poses** · {image.shape[1]}×{image.shape[0]} px"
    note += f" · rendered in {time.perf_counter() - started:.2f}s"
    if missing:
        note += f"\n\nNo subject found in frame(s) {', '.join(map(str, missing))} — try a lower threshold."
    return _rgb(image), note


# ── Event handlers ──────────────────────────────────────────────────────

def on_video(path):
    if not path:
        return "", gr.update(), gr.update()
    try:
        info = probe(path)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    duration = round(info.duration, 2)
    text = f"{info.width}×{info.height} · {info.fps:.0f} fps · {duration:.1f}s"
    return (text, gr.update(maximum=duration, value=0),
            gr.update(maximum=duration, value=min(3.0, duration)))


def on_generate(path, start, end, poses, align, density, spacing, opacity, shadow,
                *segmentation, progress=gr.Progress()):
    if not path:
        raise gr.Error("Upload a video first.")
    if end <= start:
        raise gr.Error("End time must be after start time.")
    started = time.perf_counter()
    progress(0, desc="Reading video")
    try:
        session = Session(load_clip(path, start, end))
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    session.prepare(align_method=align, backdrop_density=int(density),
                    progress=lambda fraction, message: progress(fraction, desc=message))
    keyframes = session.auto_keyframes(int(poses))
    image, note = _render(session, keyframes, _options(*segmentation), spacing, opacity, shadow)
    note += f" · {len(session.clip)} frames analysed in {time.perf_counter() - started:.1f}s"
    note += "".join(f"\n\n⚠ {warning}" for warning in session.warnings())
    return (session, keyframes, image, note, _filmstrip(session, keyframes),
            ", ".join(map(str, keyframes)), _rgb(session.panorama.image))


def _refresh(session, keyframes, look, segmentation):
    """New values for every live output after the poses or settings changed."""
    keyframes = sorted(set(keyframes))
    image, note = _render(session, keyframes, _options(*segmentation), *look)
    return keyframes, image, note, _filmstrip(session, keyframes), ", ".join(map(str, keyframes))


def _live(choose_keyframes):
    """Turn "which poses now?" into a handler for one of the live controls.

    Every live control sends the same inputs: the session, the current poses,
    the control's own value, then the look and segmentation settings.
    """
    def handler(session, keyframes, value, spacing, opacity, shadow, *segmentation, event=None):
        if session is None:
            return (gr.skip(),) * 5
        chosen = choose_keyframes(session, keyframes, value if event is None else event.index)
        return _refresh(session, chosen, (spacing, opacity, shadow), segmentation)
    return handler


def _keep(session, keyframes, value):
    return keyframes


def _repick(session, keyframes, count):
    return session.auto_keyframes(int(count))


def _toggle(session, keyframes, position):
    frame = _filmstrip_frames(session, keyframes)[position]
    return [i for i in keyframes if i != frame] if frame in keyframes else [*keyframes, frame]


def _parse(session, keyframes, text):
    try:
        chosen = [int(part) for part in text.replace(" ", "").split(",") if part]
    except ValueError:
        raise gr.Error("Frames must be comma-separated numbers, e.g. 0, 12, 30.") from None
    bad = [i for i in chosen if not 0 <= i < len(session.clip)]
    if bad:
        raise gr.Error(f"Frame(s) {bad} are outside 0–{len(session.clip) - 1}.")
    return chosen


on_setting, on_pose_count, on_frames_text = _live(_keep), _live(_repick), _live(_parse)


def on_filmstrip_click(event: gr.SelectData, *inputs):
    return _live(_toggle)(*inputs, event=event)


# ── Layout ──────────────────────────────────────────────────────────────

CSS = ".hint { font-size: 0.9em; opacity: 0.8; }"

with gr.Blocks(title="Stop-Motion Composite") as demo:
    session_state = gr.State(None)
    keyframes_state = gr.State([])

    gr.Markdown("# Stop-Motion Composite\n"
                "One image showing a whole movement — upload a clip, trim to the action, generate.")

    with gr.Row(equal_height=False):
        with gr.Column(scale=1, min_width=340):
            gr.Markdown("### 1. Video")
            video = gr.Video(label="Video", include_audio=False, height=220)
            video_info = gr.Markdown("", elem_classes=["hint"])

            gr.Markdown("### 2. Trim to the action")
            with gr.Row():
                start = gr.Slider(0, 10, value=0, step=0.05, label="Start (s)")
                end = gr.Slider(0, 10, value=3, step=0.05, label="End (s)")
            generate = gr.Button("Generate", variant="primary", size="lg")

            gr.Markdown("### 3. Refine — updates live")
            poses = gr.Slider(2, 20, value=7, step=1, label="Number of poses",
                              info="Re-picks poses evenly along the subject's path.")
            spacing = gr.Slider(0.5, 3.0, value=1.0, step=0.05, label="Spacing",
                                info="Above 1 spreads poses apart; relative positions are kept.")
            frames_text = gr.Textbox(label="Frames", placeholder="Filled in after Generate",
                                     info="Edit and press Enter, or click poses in the filmstrip.")

            with gr.Accordion("Advanced", open=False):
                opacity = gr.Slider(0.3, 1.0, value=1.0, step=0.05, label="Opacity")
                shadow = gr.Checkbox(value=True, label="Soft shadow behind each pose")
                gr.Markdown("**Cut-out**")
                method = gr.Radio([CLASSICAL, AI], value=CLASSICAL, label="Method",
                                  info=None if ai.is_available() else
                                  "AI needs `pip install onnxruntime`.")
                ai_model = gr.Dropdown(list(ai.MODELS), value=DEFAULTS.ai_model, label="AI model",
                                       info="Downloaded on first use.")
                threshold = gr.Slider(10, 80, value=DEFAULTS.threshold, step=1, label="Threshold",
                                      info="Lower catches fainter parts of the subject.")
                morph_size = gr.Slider(3, 15, value=DEFAULTS.morph_size, step=2, label="Gap closing")
                with gr.Row():
                    dilate = gr.Slider(0, 8, value=DEFAULTS.dilate, step=1, label="Grow")
                    erode = gr.Slider(0, 8, value=DEFAULTS.erode, step=1, label="Shrink")
                feather = gr.Slider(0, 20, value=DEFAULTS.feather, step=1, label="Edge feather")
                min_object = gr.Slider(0.0, 2.0, value=DEFAULTS.min_object_pct, step=0.01,
                                       label="Ignore objects below (% of frame)")
                gr.Markdown("**Alignment** — press Generate again after changing")
                align = gr.Radio(ALIGN_METHODS, value=ALIGN_METHODS[0], label="Method",
                                 info="orb: fast. flow: for snow, water, sky.")
                density = gr.Slider(3, 30, value=12, step=1, label="Backdrop frames")

        with gr.Column(scale=2):
            result = gr.Image(label="Result", interactive=False, format="png")
            status = gr.Markdown("", elem_classes=["hint"])
            filmstrip = gr.Gallery(label="Poses — click to add or remove", columns=6, height=340,
                                   allow_preview=False, object_fit="contain")
            with gr.Accordion("Backdrop", open=False):
                backdrop = gr.Image(label="Empty backdrop", interactive=False, format="png")

    segmentation = [method, ai_model, threshold, morph_size, dilate, erode, feather, min_object]
    look = [spacing, opacity, shadow]
    live_outputs = [keyframes_state, result, status, filmstrip, frames_text]

    video.change(on_video, [video], [video_info, start, end])
    generate.click(
        on_generate, [video, start, end, poses, align, density, *look, *segmentation],
        [session_state, keyframes_state, result, status, filmstrip, frames_text, backdrop])

    def live(trigger, handler, value):
        trigger(handler, [session_state, keyframes_state, value, *look, *segmentation], live_outputs)

    live(poses.release, on_pose_count, poses)
    live(frames_text.submit, on_frames_text, frames_text)
    live(filmstrip.select, on_filmstrip_click, frames_text)
    for slider in (spacing, opacity, threshold, morph_size, dilate, erode, feather, min_object):
        live(slider.release, on_setting, slider)
    for control in (shadow, method, ai_model):
        live(control.input, on_setting, control)


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, css=CSS, theme=gr.themes.Soft())
