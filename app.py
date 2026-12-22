"""Web UI for stop-motion composites.

    python app.py

Upload a clip, trim to the action, press Generate.  After that every control
under "Refine" updates the picture live, because the expensive work
(alignment, detection) is done once and cached in the session.  That includes
clicking on a different person to follow.
"""

from __future__ import annotations

import time

import cv2
import gradio as gr
import numpy as np

from stopmotion import Pick, SegmentOptions, Session, ai, load_clip, probe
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


def _picker_frame(path, time_sec: float, session: Session | None,
                  pick: dict | None) -> np.ndarray | None:
    """The frame to click on, showing who is being followed and any click made."""
    if not path:
        return None
    box = None
    if _covers(session, time_sec):
        index = session.clip.index_at(time_sec)
        frame, box = session.clip.frames[index].copy(), session.track.boxes[index]
    else:
        try:
            frame = load_clip(path, time_sec, time_sec).frames[0]
        except ValueError:
            return None
    h, w = frame.shape[:2]
    line = max(2, max(h, w) // 300)
    if box is not None:
        cv2.rectangle(frame, box[:2], box[2:], SELECTED_COLOUR, line)
    if pick and abs(pick["time"] - time_sec) < 0.02:
        centre = int(pick["x"] * w), int(pick["y"] * h)
        cv2.circle(frame, centre, line * 6, (255, 255, 255), line * 2, cv2.LINE_AA)
        cv2.circle(frame, centre, line * 6, (40, 40, 230), line, cv2.LINE_AA)
    return _rgb(frame)


def _covers(session: Session | None, time_sec: float) -> bool:
    return session is not None and session.clip.times[0] - 0.03 <= time_sec <= session.clip.times[-1] + 0.03


def _to_pick(session: Session, pick: dict | None) -> Pick | None:
    if pick is None:
        return None
    w, h = session.clip.size
    return Pick(session.clip.index_at(pick["time"]), pick["x"] * w, pick["y"] * h)


# ── Event handlers ──────────────────────────────────────────────────────

AUTOMATIC = "Following: chosen automatically. Click a person in the picture to follow them instead."
SKIP_LIVE = (gr.skip(),) * 5


def on_video(path):
    """A new video: forget the old session and pick."""
    if not path:
        return "", gr.update(), gr.update(), gr.update(), None, None, None, AUTOMATIC
    try:
        info = probe(path)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    duration = round(info.duration, 2)
    end = min(3.0, duration)
    text = f"{info.width}×{info.height} · {info.fps:.0f} fps · {duration:.1f}s"
    return (text, gr.update(maximum=duration, value=0), gr.update(maximum=duration, value=end),
            gr.update(minimum=0, maximum=end, value=0), _picker_frame(path, 0, None, None),
            None, None, AUTOMATIC)


def on_trim(path, start, end, session, pick):
    """Keep the picker inside the trimmed section."""
    if end <= start:
        return gr.skip(), gr.skip()
    return (gr.update(minimum=start, maximum=end, value=start),
            _picker_frame(path, start, session, pick))


def on_generate(path, start, end, poses, align, density, pick, picker_time,
                spacing, opacity, shadow, *segmentation, progress=gr.Progress()):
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
    if pick and not _covers(session, pick["time"]):
        gr.Warning("The person you picked is outside the trimmed section; choosing automatically.")
        pick = None
    session.prepare(align_method=align, backdrop_density=int(density), pick=_to_pick(session, pick),
                    progress=lambda fraction, message: progress(fraction, desc=message))
    look = spacing, opacity, shadow
    live = list(_refresh(session, session.auto_keyframes(int(poses)), look, segmentation))
    live[2] += f" · {len(session.clip)} frames analysed in {time.perf_counter() - started:.1f}s"
    live[2] += "".join(f"\n\n⚠ {warning}" for warning in session.warnings())
    return (session, pick, _picker_frame(path, picker_time, session, pick), _following(pick),
            _rgb(session.panorama.image), *live)


def _following(pick: dict | None) -> str:
    return f"Following: the person you clicked at {pick['time']:.2f}s." if pick else AUTOMATIC


def _change_pick(pick, path, picker_time, session, poses, look, segmentation):
    """Follow someone else: right away if the clip is analysed, else on Generate."""
    note = _following(pick)
    if session is None or (pick and not _covers(session, pick["time"])):
        if pick:
            note += " Press Generate to apply."
        return (session, pick, _picker_frame(path, picker_time, None, pick), note, gr.skip(), *SKIP_LIVE)
    try:
        session.follow(_to_pick(session, pick))
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    live = list(_refresh(session, session.auto_keyframes(int(poses)), look, segmentation))
    live[2] += "".join(f"\n\n⚠ {warning}" for warning in session.warnings())
    return (session, pick, _picker_frame(path, picker_time, session, pick), note,
            _rgb(session.panorama.image), *live)


def on_pick(event: gr.SelectData, path, picker_time, session, poses,
            spacing, opacity, shadow, *segmentation):
    shown = _picker_frame(path, picker_time, session, None)
    if shown is None:
        return (gr.skip(),) * 10
    x, y = event.index
    pick = {"time": float(picker_time), "x": x / shown.shape[1], "y": y / shown.shape[0]}
    return _change_pick(pick, path, picker_time, session, poses, (spacing, opacity, shadow), segmentation)


def on_clear_pick(path, picker_time, session, poses, spacing, opacity, shadow, *segmentation):
    return _change_pick(None, path, picker_time, session, poses, (spacing, opacity, shadow), segmentation)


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
            return SKIP_LIVE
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
    pick_state = gr.State(None)  # {"time": seconds, "x", "y": fractions of the picture}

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
            with gr.Accordion("Who to follow — click them in the picture", open=True):
                picker = gr.Image(label="Click a person", interactive=False, height=420,
                                  buttons=["fullscreen"])
                picker_time = gr.Slider(0, 3, value=0, step=0.05, label="Time (s)",
                                        info="Pick a moment where they are clear of other people.")
                with gr.Row():
                    pick_info = gr.Markdown(AUTOMATIC, elem_classes=["hint"])
                    clear_pick = gr.Button("Choose automatically", size="sm")
            result = gr.Image(label="Result", interactive=False, format="png")
            status = gr.Markdown("", elem_classes=["hint"])
            filmstrip = gr.Gallery(label="Poses — click to add or remove", columns=6, height=340,
                                   allow_preview=False, object_fit="contain")
            with gr.Accordion("Backdrop", open=False):
                backdrop = gr.Image(label="Empty backdrop", interactive=False, format="png")

    segmentation = [method, ai_model, threshold, morph_size, dilate, erode, feather, min_object]
    look = [spacing, opacity, shadow]
    live_outputs = [keyframes_state, result, status, filmstrip, frames_text]

    analysis_outputs = [session_state, pick_state, picker, pick_info, backdrop, *live_outputs]

    video.change(on_video, [video], [video_info, start, end, picker_time, picker,
                                     session_state, pick_state, pick_info])
    # "change" also fires for typed numbers, which "release" ignores; while
    # dragging, "always_last" drops the values in between that cannot keep up.
    latest = {"trigger_mode": "always_last", "show_progress": "hidden"}
    for slider in (start, end):
        slider.change(on_trim, [video, start, end, session_state, pick_state],
                      [picker_time, picker], **latest)
    picker_time.change(_picker_frame, [video, picker_time, session_state, pick_state], [picker], **latest)
    generate.click(on_generate, [video, start, end, poses, align, density, pick_state, picker_time,
                                 *look, *segmentation], analysis_outputs)
    pick_inputs = [video, picker_time, session_state, poses, *look, *segmentation]
    picker.select(on_pick, pick_inputs, analysis_outputs)
    clear_pick.click(on_clear_pick, pick_inputs, analysis_outputs)

    def live(trigger, handler, value):
        trigger(handler, [session_state, keyframes_state, value, *look, *segmentation],
                live_outputs, **latest)

    live(poses.change, on_pose_count, poses)
    live(frames_text.submit, on_frames_text, frames_text)
    live(filmstrip.select, on_filmstrip_click, frames_text)
    for slider in (spacing, opacity, threshold, morph_size, dilate, erode, feather, min_object):
        live(slider.change, on_setting, slider)
    for control in (shadow, method, ai_model):
        live(control.input, on_setting, control)


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, css=CSS, theme=gr.themes.Soft())
