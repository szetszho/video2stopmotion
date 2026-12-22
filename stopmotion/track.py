"""Find where the subject is in every frame, and choose poses along its path.

Runs on heavily downscaled frames.  The track drives keyframe selection,
tells segmentation where to look, and lets the backdrop be built with the
subject masked out.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .align import Alignment
from .background import LocalBackground
from .geometry import Box, Size, apply, rescaled, shrink_to
from .segment import Blob, difference, find_blobs

_TRACK_SIDE = 480
_TRACK_THRESHOLD = 30
_MIN_AREA = 0.0008       # of the frame
# Path scoring, in units of "one frame showing a full-strength blob".
_JUMP_COST = 8.0         # per frame-diagonal moved between linked blobs
_COLOUR_COST = 1.0       # for a complete change of colours
_SKIP_COST = 0.15        # per frame in which the subject is not seen
_MAX_SKIP = 12
# With a person picked by the user:
_LOOKALIKE = 0.93         # colour similarity (0-1) to the pick below which it is someone else
_STRANGER_COST = 20.0    # per unit of similarity short of that
_PICK_REACH = 5          # frames searched around the click for something that moved
_PICK_RADIUS = 0.06      # of the frame diagonal; how far off a click may be


@dataclass(frozen=True)
class Pick:
    """The user's answer to "follow whom?": a point on the subject in one frame."""

    index: int
    x: float                  # full-resolution frame px
    y: float


@dataclass
class Movers:
    """Everything that moves independently of the camera, per frame.

    Finding them is the slow part of tracking; choosing which one to follow
    is instant, so the choice can be changed without starting over.
    """

    blobs: list[list[Blob]]   # in downscaled pixels
    scale: float              # downscaled / full resolution
    size: Size                # full resolution


@dataclass
class Track:
    boxes: list[Box | None]   # subject box per frame, full-resolution frame px
    centers: np.ndarray       # (n, 2) subject centre per frame, frame px (NaN if not found)

    @property
    def found(self) -> np.ndarray:
        return ~np.isnan(self.centers[:, 0])


def _picked_blob(movers: Movers, pick: Pick) -> tuple[int, int]:
    """(frame, blob number) nearest to a click, looking at nearby frames if needed."""
    point = np.array([pick.x, pick.y]) * movers.scale
    radius = _PICK_RADIUS * float(np.hypot(*movers.size)) * movers.scale
    order = sorted(range(len(movers.blobs)), key=lambda i: abs(i - pick.index))
    for i in order[:2 * _PICK_REACH + 1]:
        distances = []
        for blob in movers.blobs[i]:
            x0, y0, x1, y1 = blob.box
            outside = np.maximum(0, np.maximum([x0, y0] - point, point - [x1, y1]))
            # Inside several boxes, the one centred closest to the click wins.
            distances.append((float(np.hypot(*outside)), float(np.hypot(*(point - blob.center)))))
        if distances and min(distances)[0] <= radius:
            return i, distances.index(min(distances))
    raise ValueError("Nothing is moving where you clicked. Click on the person's body, "
                     "in a frame where they are clearly visible.")


def _best_path(candidates: list[list[Blob]], diagonal: float,
               picked: tuple[int, int] | None = None) -> dict[int, Blob]:
    """The most plausible single object through the clip (dynamic programming).

    Movement is judged in *frame* coordinates: whoever films a sport keeps
    the athlete in view, so the subject drifts slowly across the frame while
    trees, posts and other parallax sweep through it.  Frames may be skipped,
    so a subject passing behind something is picked up again afterwards.

    With ``picked`` (frame, blob number), the path has to go through that
    blob and stays with whatever has similar colours, however small.
    """
    top = max((b.strength for blobs in candidates for b in blobs), default=0)
    if top == 0:
        return {}
    chosen = candidates[picked[0]][picked[1]] if picked else None
    if chosen is not None:
        top = max(chosen.strength, 1e-6)  # size relative to the pick, not to bystanders
    centers = [np.array([b.center for b in blobs]).reshape(-1, 2) for blobs in candidates]
    colours = [np.array([b.colour for b in blobs]) for blobs in candidates]
    scores: list[np.ndarray] = []
    links: list[list[tuple[int, int] | None]] = []
    for i, blobs in enumerate(candidates):
        reward = np.array([np.sqrt(b.strength / top) for b in blobs])
        if chosen is not None and blobs:
            likeness = colours[i] @ chosen.colour
            reward = np.minimum(reward, 1) - _STRANGER_COST * np.maximum(0, _LOOKALIKE - likeness)
            if i == picked[0]:
                reward[picked[1]] = 1e6  # outweighs any path that avoids it
        best, link = np.zeros(len(blobs)), [None] * len(blobs)
        for j in range(max(0, i - _MAX_SKIP - 1), i):
            if not blobs or not candidates[j]:
                continue
            jump = np.linalg.norm(centers[i][:, None] - centers[j][None], axis=2) / diagonal
            change = 1.0 - colours[i] @ colours[j].T
            total = (scores[j][None] - _JUMP_COST * jump - _COLOUR_COST * change
                     - _SKIP_COST * (i - j - 1))
            pick = total.argmax(axis=1)
            value = total[np.arange(len(blobs)), pick]
            for k in np.flatnonzero(value > best):
                best[k], link[k] = value[k], (j, int(pick[k]))
        scores.append(reward + best)
        links.append(link)

    i = max((i for i in range(len(scores)) if len(scores[i])), key=lambda i: scores[i].max())
    node: tuple[int, int] | None = (i, int(scores[i].argmax()))
    path = {}
    while node is not None:
        i, k = node
        path[i] = candidates[i][k]
        node = links[i][k]
    return path


def find_movers(frames: list[np.ndarray], alignment: Alignment, fps: float) -> Movers:
    """Detect everything that moves in each frame of an aligned clip."""
    small = [shrink_to(f, _TRACK_SIDE) for f in frames]
    h, w = small[0].shape[:2]
    scale = w / frames[0].shape[1]
    background = LocalBackground(
        small, Alignment(to_reference=alignment.to_reference, lost=alignment.lost,
                         steps=[rescaled(s, scale) for s in alignment.steps]), fps)
    min_area = max(12, int(w * h * _MIN_AREA))
    blobs = []
    for i, frame in enumerate(small):
        diff = difference(frame, *background.view(i, (0, 0, w, h)), denoise=False)
        blobs.append(find_blobs(frame, diff, _TRACK_THRESHOLD, min_area))
    return Movers(blobs=blobs, scale=scale, size=(frames[0].shape[1], frames[0].shape[0]))


def follow(movers: Movers, pick: Pick | None = None) -> Track:
    """Follow the picked person, or the most prominent mover, through the clip.

    Raises ValueError if ``pick`` is not on anything that moves.
    """
    w, h = movers.size
    picked = _picked_blob(movers, pick) if pick else None
    diagonal = float(np.hypot(w, h)) * movers.scale
    boxes: list[Box | None] = [None] * len(movers.blobs)
    centers = np.full((len(boxes), 2), np.nan)
    for i, blob in _best_path(movers.blobs, diagonal, picked).items():
        x0, y0, x1, y1 = (v / movers.scale for v in blob.box)
        boxes[i] = (int(x0), int(y0), min(w, int(np.ceil(x1))), min(h, int(np.ceil(y1))))
        centers[i] = np.array(blob.center) / movers.scale
    return Track(boxes=boxes, centers=centers)


def canvas_positions(track: Track, transforms: list[np.ndarray]) -> np.ndarray:
    """Subject centres in canvas coordinates (NaN rows where not found)."""
    out = np.full_like(track.centers, np.nan)
    for i in np.flatnonzero(track.found):
        out[i] = apply(transforms[i], track.centers[i])[0]
    return out


def select_keyframes(positions: np.ndarray, count: int) -> list[int]:
    """Pick ``count`` frames spaced evenly along the subject's path.

    Even spacing in *distance travelled* (not time) spreads the poses out on
    the canvas: fast sections are not left sparse and slow sections do not
    pile up on top of each other.
    """
    n = len(positions)
    found = np.flatnonzero(~np.isnan(positions[:, 0]))
    if len(found) < 2:
        # No usable track: fall back to even spacing in time.
        return sorted(set(np.linspace(0, n - 1, min(count, n)).round().astype(int).tolist()))
    if len(found) <= count:
        return found.tolist()

    # Light smoothing so jitter in the detected centre does not inflate distance.
    path = cv2.blur(positions[found], (1, 5), borderType=cv2.BORDER_REPLICATE)
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    travelled = np.concatenate([[0.0], np.cumsum(steps + 1e-6)])
    targets = np.linspace(0, travelled[-1], count)
    picks = np.abs(travelled[None] - targets[:, None]).argmin(axis=1)
    return sorted(set(found[picks].tolist()))
