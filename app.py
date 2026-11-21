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

FILMSTRIP_SIZE = 24
SELECTED_COLOUR = (60, 200, 60)  # BGR border on chosen poses
CLASSICAL, AI = "Background subtraction", "AI model"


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
    return (session, keyframes, image, note, _filmstrip(session, keyframes),
            ", ".join(map(str, keyframes)), _rgb(session.panorama.image))


def _update(session, keyframes, spacing, opacity, shadow, segmentation):
    keyframes = sorted(set(keyframes))
    image, note = _render(session, keyframes, _options(*segmentation), spacing, opacity, shadow)
    return keyframes, image, note, _filmstrip(session, keyframes), ", ".join(map(str, keyframes))


def on_setting(session, keyframes, spacing, opacity, shadow, *segmentation):
    if session is None:
        return (gr.skip(),) * 5
    return _update(session, keyframes, spacing, opacity, shadow, segmentation)


def on_pose_count(session, poses, spacing, opacity, shadow, *segmentation):
    if session is None:
        return (gr.skip(),) * 5
    return _update(session, session.auto_keyframes(int(poses)), spacing, opacity, shadow, segmentation)


def on_filmstrip_click(event: gr.SelectData, session, keyframes, spacing, opacity, shadow,
                       *segmentation):
    if session is None:
        return (gr.skip(),) * 5
    frame = _filmstrip_frames(session, keyframes)[event.index]
    keyframes = [i for i in keyframes if i != frame] if frame in keyframes else keyframes + [frame]
    return _update(session, keyframes, spacing, opacity, shadow, segmentation)


def on_frames_text(session, text, spacing, opacity, shadow, *segmentation):
    if session is None:
        raise gr.Error("Generate a composite first.")
    try:
        keyframes = [int(part) for part in text.replace(" ", "").split(",") if part]
    except ValueError:
        raise gr.Error("Frames must be comma-separated numbers, e.g. 0, 12, 30.") from None
    bad = [i for i in keyframes if not 0 <= i < len(session.clip)]
    if bad:
        raise gr.Error(f"Frame(s) {bad} are outside 0–{len(session.clip) - 1}.")
    return _update(session, keyframes, spacing, opacity, shadow, segmentation)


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
                ai_model = gr.Dropdown(list(ai.MODELS), value="u2netp", label="AI model",
                                       info="Downloaded on first use.")
                threshold = gr.Slider(10, 80, value=35, step=1, label="Threshold",
                                      info="Lower catches fainter parts of the subject.")
                morph_size = gr.Slider(3, 15, value=7, step=2, label="Gap closing")
                with gr.Row():
                    dilate = gr.Slider(0, 8, value=0, step=1, label="Grow")
                    erode = gr.Slider(0, 8, value=0, step=1, label="Shrink")
                feather = gr.Slider(0, 20, value=3, step=1, label="Edge feather")
                min_object = gr.Slider(0.0, 2.0, value=0.05, step=0.01, label="Ignore objects below (% of frame)")
                gr.Markdown("**Alignment** — press Generate again after changing")
                align = gr.Radio(["orb", "flow"], value="orb", label="Method",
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

    poses.release(on_pose_count, [session_state, poses, *look, *segmentation], live_outputs)
    setting_inputs = [session_state, keyframes_state, *look, *segmentation]
    for slider in (spacing, opacity, threshold, morph_size, dilate, erode, feather, min_object):
        slider.release(on_setting, setting_inputs, live_outputs)
    for control in (shadow, method, ai_model):
        control.input(on_setting, setting_inputs, live_outputs)
    filmstrip.select(on_filmstrip_click, setting_inputs, live_outputs)
    frames_text.submit(on_frames_text, [session_state, frames_text, *look, *segmentation], live_outputs)


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, css=CSS, theme=gr.themes.Soft())
