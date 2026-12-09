"""Photograph the seed on a screen without inventing a new person.

FLUX treats a screen-replay prompt as a new portrait. Those frames score
as identity under 0.1. The seed pixels stay. The requested cues are painted
on top, lightly enough that the face is still the same person and still
large in the frame.
"""

from __future__ import annotations

from PIL import Image


def apply_screen_replay(
    image: Image.Image,
    device: str = "phone",
    cues: list[str] | None = None,
    detail: str = "",
) -> Image.Image:
    """Return the seed as a display capture with the named cues."""
    import numpy as np

    from gpu_worker.jobs import cues_mentioned

    chosen = [str(cue) for cue in (cues or []) if str(cue).strip()]
    if len(chosen) < 2:
        chosen = cues_mentioned(detail)
    if len(chosen) < 2:
        chosen = ["moire_pixel_grid", "gamma_contrast_shift"]

    rgb = image.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32)
    height, width = arr.shape[:2]

    if "gamma_contrast_shift" in chosen:
        arr = _gamma(arr)
    if "moire_pixel_grid" in chosen:
        arr = _moire(arr)
    if "screen_glare_hotspots" in chosen:
        arr = _glare(arr)
    if "perspective_keystone_distortion" in chosen:
        # A few percent of keystone. A large warp is the 27% wider-face penalty.
        arr = _keystone(arr, inset=0.045)
    arr = _bezel(arr, device, strong="edge_crop_cues" in chosen)
    return Image.fromarray(np.clip(arr, 0, 255).astype("uint8"), "RGB")


def _gamma(arr):
    import numpy as np

    unit = np.clip(arr / 255.0, 0.0, 1.0)
    # Display capture is a bit brighter and a bit more contrasty than the seed.
    graded = np.clip(unit, 0.0, 1.0) ** 0.86
    graded = (graded - 0.5) * 1.10 + 0.5
    return np.clip(graded, 0.0, 1.0) * 255.0


def _moire(arr):
    import numpy as np

    height, width = arr.shape[:2]
    columns = np.arange(width, dtype=np.float32)
    rows = np.arange(height, dtype=np.float32)[:, None]
    grid = np.zeros_like(arr)
    phase = np.floor(columns) % 3
    grid[..., 0] = (phase == 0) * 26
    grid[..., 1] = (phase == 1) * 18
    grid[..., 2] = (phase == 2) * 22
    beat = 7.0 * np.sin(rows * 0.45)
    return arr + grid + beat[..., None]


def _glare(arr):
    import numpy as np

    height, width = arr.shape[:2]
    yy, xx = np.mgrid[0:height, 0:width]
    spots = (
        (width * 0.18, height * 0.16, width * 0.22),
        (width * 0.82, height * 0.20, width * 0.16),
    )
    glare = np.zeros((height, width), dtype=np.float32)
    for cx, cy, radius in spots:
        glare += np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * radius * radius))
    # Keep the hotspots off a full-face wash. The eyes stay readable.
    return arr + (glare[..., None] * np.array([78, 78, 70], dtype=np.float32))


def _keystone(arr, inset: float):
    """Narrow the top a little so the photo was taken off-axis."""
    import numpy as np

    height, width = arr.shape[:2]
    out = np.empty_like(arr)
    center = (width - 1) / 2.0
    columns = np.arange(width, dtype=np.float32)
    for y in range(height):
        scale = (1.0 - inset) + inset * (y / max(height - 1, 1))
        src = np.clip((columns - center) / max(scale, 0.5) + center, 0, width - 1)
        left = np.floor(src).astype(np.int32)
        right = np.minimum(left + 1, width - 1)
        frac = (src - left)[:, None]
        out[y] = arr[y, left] * (1.0 - frac) + arr[y, right] * frac
    return out


def _bezel(arr, device: str, strong: bool):
    """A thin device frame. The face stays well above a tenth of the picture."""
    import numpy as np

    height, width = arr.shape[:2]
    frac = 0.045 if strong else 0.028
    if device in {"tv", "monitor"}:
        frac *= 0.7
    margin = max(3, int(min(height, width) * frac))
    frame = arr.copy()
    frame[:margin, :] *= 0.12
    frame[-margin:, :] *= 0.12
    frame[:, :margin] *= 0.12
    frame[:, -margin:] *= 0.12
    # One bright inner edge, the way a photographed bezel catches light.
    edge = max(1, margin // 5)
    frame[margin : margin + edge, margin:-margin] = np.maximum(
        frame[margin : margin + edge, margin:-margin], 180
    )
    if device == "laptop":
        chin = max(margin, int(height * 0.06))
        frame[-chin:, :] *= 0.35
    return frame
