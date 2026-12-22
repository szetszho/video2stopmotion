"""Command line: ``python -m stopmotion clip.mp4 -o composite.png``."""

from __future__ import annotations

import argparse
import sys
import time

import cv2

from .align import METHODS
from .pipeline import DEFAULT_OPTIONS, SEGMENT_METHODS, SegmentOptions, Session
from .track import Pick
from .video import load_clip


def parse_frames(text: str) -> list[int]:
    return [int(part) for part in text.replace(" ", "").split(",") if part]


def parse_pick(text: str) -> tuple[float, float, float]:
    time_sec, x, y = (float(part) for part in text.split(","))
    if not (0 <= x <= 1 and 0 <= y <= 1):
        raise argparse.ArgumentTypeError("X and Y are fractions of the picture, from 0 to 1")
    return time_sec, x, y


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="stopmotion", description=__doc__)
    p.add_argument("video")
    p.add_argument("-o", "--output", default="composite.png")
    p.add_argument("--start", type=float, default=0.0, help="start time in seconds")
    p.add_argument("--end", type=float, default=None, help="end time in seconds")
    p.add_argument("--poses", type=int, default=7, help="number of poses to pick automatically")
    p.add_argument("--frames", type=parse_frames, default=None,
                   help="explicit comma-separated frame indices (overrides --poses)")
    p.add_argument("--follow", type=parse_pick, default=None, metavar="TIME,X,Y",
                   help="who to follow: a point on them at TIME seconds, with X and Y as "
                        "fractions of the width and height (e.g. 2.5,0.4,0.6)")
    p.add_argument("--spacing", type=float, default=1.0, help=">1 spreads poses apart")
    p.add_argument("--opacity", type=float, default=1.0)
    p.add_argument("--no-shadow", action="store_true")
    p.add_argument("--align", choices=METHODS, default=METHODS[0])
    p.add_argument("--backdrop-frames", type=int, default=12)
    p.add_argument("--segment", choices=SEGMENT_METHODS, default=DEFAULT_OPTIONS.method)
    p.add_argument("--ai-model", default=DEFAULT_OPTIONS.ai_model)
    p.add_argument("--threshold", type=int, default=DEFAULT_OPTIONS.threshold)
    p.add_argument("--max-side", type=int, default=1920, help="downscale larger videos to this")
    p.add_argument("--save-backdrop", default=None, help="also write the empty backdrop here")
    args = p.parse_args(argv)

    started = time.perf_counter()
    try:
        clip = load_clip(args.video, args.start, args.end, max_side=args.max_side)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    session = Session(clip)
    pick = None
    if args.follow:
        at, x, y = args.follow
        pick = Pick(clip.index_at(at), x * clip.size[0], y * clip.size[1])
    session.prepare(align_method=args.align, backdrop_density=args.backdrop_frames, pick=pick)

    frames = args.frames if args.frames is not None else session.auto_keyframes(args.poses)
    bad = [i for i in frames if not 0 <= i < len(clip)]
    if bad:
        print(f"error: frame indices out of range (clip has {len(clip)} frames): {bad}",
              file=sys.stderr)
        return 1
    options = SegmentOptions(method=args.segment, ai_model=args.ai_model, threshold=args.threshold)
    try:
        image = session.render(frames, options, spacing=args.spacing, opacity=args.opacity,
                               shadow=not args.no_shadow)
    except (RuntimeError, ValueError) as exc:  # e.g. onnxruntime or the model is missing
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if not cv2.imwrite(args.output, image):
        print(f"error: could not write {args.output}", file=sys.stderr)
        return 1
    if args.save_backdrop:
        cv2.imwrite(args.save_backdrop, session.panorama.image)

    missing = [i for i in frames if session.layer(i, options) is None]
    print(f"{args.output}: {image.shape[1]}x{image.shape[0]}, "
          f"{len(frames) - len(missing)} poses from frames {frames} "
          f"in {time.perf_counter() - started:.1f}s")
    for warning in session.warnings():
        print(f"warning: {warning}", file=sys.stderr)
    if missing:
        print(f"warning: no subject found in frames {missing}", file=sys.stderr)
    return 0
