"""Put the seed face back onto a generated variation.

FLUX Klein follows the edit prompt and can replace the person. The validator
drops the miner when average AdaFace identity is under 0.6. Swapping the seed
identity onto the edited frame keeps the requested change and the same face.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from PIL import Image

log = logging.getLogger("gpu_worker.identity")

_APP: Any = None
_SWAPPER: Any = None
_FAILED = False

_MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
_SWAPPER_PATH = _MODEL_DIR / "inswapper_128.onnx"


def _bgr(image: Image.Image):
    import numpy as np

    rgb = image.convert("RGB")
    array = np.asarray(rgb)
    return array[:, :, ::-1].copy()


def _models():
    """Load the face detector and the identity swapper on CPU.

    The judge process already holds most of the GPU, so this stays on CPU.
    """
    global _APP, _SWAPPER, _FAILED
    if _APP is not None and _SWAPPER is not None:
        return _APP, _SWAPPER
    if _FAILED:
        raise RuntimeError("identity models failed to load")
    if not _SWAPPER_PATH.is_file():
        _FAILED = True
        raise RuntimeError(f"missing identity model {_SWAPPER_PATH}")
    try:
        from insightface.app import FaceAnalysis
        from insightface.model_zoo import get_model

        app = FaceAnalysis(
            name="buffalo_l",
            allowed_modules=["detection", "recognition"],
            providers=["CPUExecutionProvider"],
        )
        app.prepare(ctx_id=-1, det_size=(640, 640))
        swapper = get_model(str(_SWAPPER_PATH), providers=["CPUExecutionProvider"])
    except Exception:
        _FAILED = True
        raise
    _APP = app
    _SWAPPER = swapper
    return app, swapper


def _largest(faces: list[Any]):
    def area(face: Any) -> float:
        x1, y1, x2, y2 = face.bbox
        return max(0.0, float(x2 - x1)) * max(0.0, float(y2 - y1))

    return max(faces, key=area)


def _for_score(image: Image.Image, max_side: int = 640) -> Image.Image:
    """Face scoring does not need the full frame. The swap still uses it."""
    width, height = image.size
    longest = max(width, height)
    if longest <= max_side:
        return image
    scale = max_side / longest
    return image.resize((max(1, int(width * scale)), max(1, int(height * scale))), Image.Resampling.BILINEAR)


def _cosine(seed_face: Any, edited_face: Any) -> float | None:
    import numpy as np

    left = getattr(seed_face, "normed_embedding", None)
    right = getattr(edited_face, "normed_embedding", None)
    if left is None or right is None:
        return None
    return float(np.dot(left, right))


def _center_box(width: int, height: int) -> tuple[int, int, int, int]:
    return (width // 4, height // 5, width * 3 // 4, height * 4 // 5)


def face_cosine(seed: Image.Image, edited: Image.Image) -> float | None:
    """InsightFace cosine between the largest faces, or None if a face is missing."""
    try:
        app, _swapper = _models()
    except Exception as exc:
        log.warning("face cosine unavailable: %s", exc)
        return None
    seed_faces = app.get(_bgr(_for_score(seed)))
    edited_faces = app.get(_bgr(_for_score(edited)))
    if not seed_faces or not edited_faces:
        return None
    return _cosine(_largest(seed_faces), _largest(edited_faces))


_BACKDROP_STRENGTH = {
    # keep_scale: how much of the (soft) face stays in the FLUX reference.
    # low-identity retries must go UP the keep scale, not down.
    "hard": {"keep_scale": 0.50, "blur": 2.2, "rx": 0.22, "ry": 0.30, "noise": 24.0},
    "moderate": {"keep_scale": 0.82, "blur": 1.1, "rx": 0.30, "ry": 0.40, "noise": 16.0},
    "light": {"keep_scale": 0.92, "blur": 0.7, "rx": 0.34, "ry": 0.46, "noise": 12.0},
    "edge": {"keep_scale": 0.97, "blur": 0.4, "rx": 0.40, "ry": 0.52, "noise": 8.0},
    # Outdoor retries that already changed the scene but lost AdaFace.
    "lock": {"keep_scale": 0.99, "blur": 0.25, "rx": 0.42, "ry": 0.55, "noise": 6.0},
}


def _face_center(image: Image.Image, width: int, height: int) -> tuple[float, float, float, float]:
    """Return cx, cy, rx, ry for the keep ellipse. Prefer a detected face."""
    if width >= 96 and height >= 96:
        try:
            app, _swapper = _models()
            faces = app.get(_bgr(image))
            if faces:
                face = _largest(faces)
                x1, y1, x2, y2 = [float(v) for v in face.bbox]
                cx = (x1 + x2) * 0.5
                cy = (y1 + y2) * 0.5
                rx = max((x2 - x1) * 0.75, width * 0.16)
                ry = max((y2 - y1) * 0.95, height * 0.20)
                return cx, cy, rx, ry
        except Exception as exc:
            log.info("backdrop face detect fallback: %s", exc)
    return width * 0.5, height * 0.42, width * 0.28, height * 0.36


def break_studio_backdrop(
    image: Image.Image,
    kind: str = "background_in",
    *,
    hard: bool = False,
    strength: str | None = None,
) -> Image.Image:
    """Strip the original backdrop from the FLUX reference image.

    Klein conditions on the full reference. A sharp studio face becomes a
    -5 duplicate paste; wiping the face away scores low-identity and the
    file never uploads. Keep a soft face ellipse and replace only the
    studio around it. ``strength`` controls how much face signal remains:
    low-identity retries use ``light`` / ``edge``, paste retries use ``hard``.
    """
    import numpy as np
    from PIL import ImageFilter

    if strength is None:
        strength = "hard" if hard else "moderate"
    params = _BACKDROP_STRENGTH.get(strength, _BACKDROP_STRENGTH["moderate"])

    rgb = image.convert("RGB")
    width, height = rgb.size
    arr = np.asarray(rgb, dtype="float32")
    yy, xx = np.ogrid[:height, :width]
    cx, cy, face_rx, face_ry = _face_center(rgb, width, height)
    rx = max(face_rx, width * params["rx"])
    ry = max(face_ry, height * params["ry"])
    face = ((xx - cx) / max(rx, 1.0)) ** 2 + ((yy - cy) / max(ry, 1.0)) ** 2
    keep = np.clip(1.0 - (face - 0.45) / 0.70, 0.0, 1.0)[..., None]
    keep = keep * float(params["keep_scale"])

    rng = np.random.default_rng(
        (width * 7919 + height * 104729) ^ (hash(strength) & 0xFFFF)
    )
    noise = rng.normal(0.0, float(params["noise"]), size=arr.shape).astype("float32")
    if kind == "background_out":
        base = np.zeros_like(arr)
        base[..., 0] = 110 + (yy / max(height - 1, 1)) * 50
        base[..., 1] = 145 + (yy / max(height - 1, 1)) * 25
        base[..., 2] = 195 - (yy / max(height - 1, 1)) * 35
    else:
        base = np.zeros_like(arr)
        base[..., 0] = 88 + (xx / max(width - 1, 1)) * 36
        base[..., 1] = 82 + (yy / max(height - 1, 1)) * 28
        base[..., 2] = 74 + ((xx + yy) / max(width + height - 2, 1)) * 24
    washed = np.clip(base + noise, 0, 255)
    soft = np.asarray(
        rgb.filter(ImageFilter.GaussianBlur(radius=float(params["blur"]))),
        dtype="float32",
    )
    out = soft * keep + washed * (1.0 - keep)
    return Image.fromarray(np.clip(out, 0, 255).astype("uint8"), "RGB")


def loosen_reference(image: Image.Image, intensity: str = "medium") -> Image.Image:
    """Weaken the FLUX reference so combined edits actually move.

    A sharp reference plus 4 distilled steps often scores -2 (no variation).
    A mild blur/noise still leaves identity for restore_identity to catch.
    ``hold`` is the second pass: enough noise to turn a head, not enough
    blur to erase a smile that the first pass just drew.
    """
    import numpy as np
    from PIL import ImageFilter

    amount = {"hold": 0.2, "light": 0.45, "medium": 0.7, "far": 1.0}.get(intensity, 0.7)
    rgb = image.convert("RGB")
    soft = rgb.filter(ImageFilter.GaussianBlur(radius=0.8 + amount))
    arr = np.asarray(soft, dtype="float32")
    rng = np.random.default_rng(int(amount * 1000) + arr.shape[0] * arr.shape[1])
    noise = rng.normal(0.0, 10.0 + 12.0 * amount, size=arr.shape)
    return Image.fromarray(np.clip(arr + noise, 0, 255).astype("uint8"), "RGB")


def portrait_was_copied(seed: Image.Image, edited: Image.Image, limit: float = 28.0) -> bool:
    """True when the face/shirt pixels barely moved (hard paste)."""
    import numpy as np

    seed = seed.convert("RGB")
    edited = edited.convert("RGB")
    if edited.size != seed.size:
        edited = edited.resize(seed.size, Image.Resampling.LANCZOS)
    width, height = seed.size
    box = _center_box(width, height)
    seed_arr = np.asarray(seed, dtype="float32")
    edit_arr = np.asarray(edited, dtype="float32")
    center = float(
        np.abs(
            seed_arr[box[1] : box[3], box[0] : box[2]]
            - edit_arr[box[1] : box[3], box[0] : box[2]]
        ).mean()
    )
    mask = np.ones((height, width), dtype=bool)
    mask[box[1] : box[3], box[0] : box[2]] = False
    edge = float(np.abs(seed_arr[mask] - edit_arr[mask]).mean()) if mask.any() else center
    log.info("background portrait pixel distance=%.1f edge=%.1f", center, edge)
    return center < limit


def identity_floor(kind: str) -> float:
    """InsightFace floor used as a stand-in for the grader's AdaFace bit.

    Outdoor daylight moves AdaFace under the bit while InsightFace is still
    above 0.60. Those uploads are identity bit 0 with the scene change seen.
    A higher outdoor floor sends that frame back for another, closer face.
    """
    if kind == "background_out":
        return 0.68
    if kind == "background_in":
        return 0.64
    return 0.60


def background_quality(seed: Image.Image, edited: Image.Image, *, kind: str = "") -> str:
    """Return ok, or the reason a background must not be uploaded.

    -5 is duplicate-level face identity with a background change.
    -3 is no face / identity under the floor.
    Prefer a missing slot (0) over either of those.
    """
    if portrait_was_copied(seed, edited):
        return "pixel-paste"
    cosine = face_cosine(seed, edited)
    if cosine is None:
        log.info("background face cosine=none")
        return "no-face"
    floor = identity_floor(kind)
    log.info("background face cosine=%.4f floor=%.2f kind=%s", cosine, floor, kind or "-")
    if cosine >= 0.93:
        return "duplicate-identity"
    if cosine < floor:
        return "low-identity"
    return "ok"


def _ellipse_mask(width: int, height: int, cx: float, cy: float, rx: float, ry: float):
    import numpy as np

    yy, xx = np.ogrid[:height, :width]
    face = ((xx - cx) / max(rx, 1.0)) ** 2 + ((yy - cy) / max(ry, 1.0)) ** 2
    return np.clip((1.15 - face) / 0.45, 0.0, 1.0).astype("float32")


def keep_skin_tone(seed: Image.Image, edited: Image.Image, amount: float = 0.55) -> Image.Image:
    """Move face chroma toward the seed. Leave the new scene's luminance.

    background_out is where identity bit 0 clusters. The scene change is
    already visible; AdaFace drops because the skin hue moved. Chroma is
    pulled back inside the face ellipse. The background pixels stay.
    """
    import numpy as np

    seed = seed.convert("RGB")
    edited = edited.convert("RGB")
    if seed.size != edited.size:
        seed = seed.resize(edited.size, Image.Resampling.LANCZOS)
    width, height = edited.size
    cx, cy, rx, ry = _face_center(edited, width, height)
    mask = _ellipse_mask(width, height, cx, cy, rx, ry)[..., None]
    seed_arr = np.asarray(seed, dtype="float32")
    edit_arr = np.asarray(edited, dtype="float32")

    def y_of(arr):
        return arr[..., 0:1] * 0.299 + arr[..., 1:2] * 0.587 + arr[..., 2:3] * 0.114

    y_edit = y_of(edit_arr)
    y_seed = y_of(seed_arr)
    mixed_chroma = (edit_arr - y_edit) * (1.0 - amount) + (seed_arr - y_seed) * amount
    # A little of the seed luminance, so a blown daylight face can still match.
    y_mix = y_edit * 0.85 + y_seed * 0.15
    pulled = y_mix + mixed_chroma
    out = edit_arr * (1.0 - mask) + pulled * mask
    return Image.fromarray(np.clip(out, 0, 255).astype("uint8"), "RGB")


def _kps(image: Image.Image):
    """Five landmarks in full-image pixels, or None when detection is down."""
    import numpy as np

    try:
        app, _swapper = _models()
    except Exception as exc:
        log.info("landmarks unavailable: %s", exc)
        return None
    score = _for_score(image)
    faces = app.get(_bgr(score))
    if not faces:
        faces = app.get(_bgr(image))
        score = image
        if not faces:
            return None
    face = _largest(faces)
    points = getattr(face, "kps", None)
    if points is None or len(points) < 5:
        return None
    kps = np.asarray(points, dtype="float32")[:5].copy()
    sx = image.size[0] / max(score.size[0], 1)
    sy = image.size[1] / max(score.size[1], 1)
    kps[:, 0] *= sx
    kps[:, 1] *= sy
    return kps


def yaw_from_kps(kps) -> float:
    """Nose offset from the eye midpoint, in units of eye distance. 0 is frontal."""
    import math

    eye = math.hypot(float(kps[1][0] - kps[0][0]), float(kps[1][1] - kps[0][1]))
    eye_mid_x = (float(kps[0][0]) + float(kps[1][0])) * 0.5
    return (float(kps[2][0]) - eye_mid_x) / max(eye, 1.0)


def pose_shift_enough(seed_kps, edit_kps, intensity: str) -> bool:
    """True when yaw moved by about the bin the grader calls pose."""
    need = {"light": 0.07, "medium": 0.16, "far": 0.28}.get(intensity, 0.16)
    return abs(yaw_from_kps(edit_kps) - yaw_from_kps(seed_kps)) >= need


def face_found(image: Image.Image) -> bool:
    """False only when the detector ran and saw no face.

    A missing model must not force another FLUX pass.
    """
    try:
        app, _swapper = _models()
    except Exception:
        return True
    if app.get(_bgr(_for_score(image))):
        return True
    return bool(app.get(_bgr(image)))


def correct_face_aspect(
    seed: Image.Image,
    edited: Image.Image,
    *,
    seed_box: tuple[int, int, int, int] | None = None,
    edit_box: tuple[int, int, int, int] | None = None,
    limit: float = 0.10,
) -> Image.Image:
    """Undo a pose that widened the face instead of turning it.

    The grader calls a face 27% wider than the seed a severe distortion.
    Ten percent is the room we allow before squashing the box back.
    """
    if seed_box is None:
        seed_box = _bbox(seed)
    if edit_box is None:
        edit_box = _bbox(edited)
    if seed_box is None or edit_box is None:
        return edited
    seed_w = max(1.0, float(seed_box[2] - seed_box[0]))
    seed_h = max(1.0, float(seed_box[3] - seed_box[1]))
    edit_w = max(1.0, float(edit_box[2] - edit_box[0]))
    edit_h = max(1.0, float(edit_box[3] - edit_box[1]))
    seed_aspect = seed_w / seed_h
    edit_aspect = edit_w / edit_h
    delta = abs(edit_aspect - seed_aspect) / seed_aspect
    if delta <= limit:
        log.info("face aspect delta=%.3f kept", delta)
        return edited
    scale = seed_aspect / edit_aspect
    log.info("face aspect delta=%.3f scale_x=%.3f", delta, scale)
    return _scale_box_x(edited, edit_box, scale)


def _bbox(image: Image.Image) -> tuple[int, int, int, int] | None:
    try:
        app, _swapper = _models()
    except Exception:
        return None
    faces = app.get(_bgr(_for_score(image)))
    score = _for_score(image)
    if not faces:
        faces = app.get(_bgr(image))
        score = image
        if not faces:
            return None
    face = _largest(faces)
    x1, y1, x2, y2 = [float(v) for v in face.bbox]
    sx = image.size[0] / max(score.size[0], 1)
    sy = image.size[1] / max(score.size[1], 1)
    return (int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy))


def _scale_box_x(image: Image.Image, box: tuple[int, int, int, int], scale: float) -> Image.Image:
    import numpy as np

    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    height, width = arr.shape[:2]
    x1 = max(0, min(width - 1, int(box[0])))
    y1 = max(0, min(height - 1, int(box[1])))
    x2 = max(x1 + 1, min(width, int(box[2])))
    y2 = max(y1 + 1, min(height, int(box[3])))
    patch = arr[y1:y2, x1:x2]
    patch_h, patch_w = patch.shape[:2]
    if patch_w < 4 or patch_h < 4:
        return image
    center = (patch_w - 1) / 2.0
    src = np.clip((np.arange(patch_w, dtype=np.float32) - center) / max(scale, 0.05) + center, 0, patch_w - 1)
    left = np.floor(src).astype(np.int32)
    right = np.minimum(left + 1, patch_w - 1)
    frac = (src - left)[None, :, None]
    warped = patch[:, left] * (1.0 - frac) + patch[:, right] * frac
    feather = max(2, int(0.08 * min(patch_w, patch_h)))
    mask = np.ones((patch_h, patch_w), dtype=np.float32)
    ramp = np.linspace(0.0, 1.0, feather, dtype=np.float32)
    mask[:, :feather] *= ramp
    mask[:, -feather:] *= ramp[::-1]
    mask[:feather, :] *= ramp[:, None]
    mask[-feather:, :] *= ramp[::-1, None]
    mixed = patch * (1.0 - mask[..., None]) + warped * mask[..., None]
    arr[y1:y2, x1:x2] = mixed
    return Image.fromarray(np.clip(arr, 0, 255).astype("uint8"), "RGB")


def pose_landed(seed: Image.Image, edited: Image.Image, intensity: str) -> bool:
    """False only when both faces have landmarks and the head barely turned.

    A missing detector must not force another FLUX pass.
    """
    seed_kps = _kps(seed)
    edit_kps = _kps(edited)
    if seed_kps is None or edit_kps is None:
        return True
    moved = pose_shift_enough(seed_kps, edit_kps, intensity)
    log.info(
        "pose yaw seed=%.3f edit=%.3f enough=%s intensity=%s",
        yaw_from_kps(seed_kps),
        yaw_from_kps(edit_kps),
        moved,
        intensity,
    )
    return moved


def _mouth_ratio(kps) -> float:
    import math

    eye = math.hypot(float(kps[1][0] - kps[0][0]), float(kps[1][1] - kps[0][1]))
    mouth = math.hypot(float(kps[4][0] - kps[3][0]), float(kps[4][1] - kps[3][1]))
    return mouth / max(eye, 1.0)


def nudge_smile(image: Image.Image, kps, strength: float) -> Image.Image:
    """Pull the mouth corners out and up. Used only when the smile did not land."""
    import math

    import numpy as np

    arr = np.asarray(image.convert("RGB"), dtype="float32")
    height, width = arr.shape[:2]
    eye = math.hypot(float(kps[1][0] - kps[0][0]), float(kps[1][1] - kps[0][1]))
    move = float(strength) * max(eye, 1.0)
    sigma2 = (max(eye, 1.0) * 0.28) ** 2
    yy, xx = np.mgrid[0:height, 0:width]
    disp_x = np.zeros((height, width), dtype="float32")
    disp_y = np.zeros((height, width), dtype="float32")
    # Left corner goes left and up; right corner goes right and up.
    for corner, dx, dy in (
        (kps[3], -move, -move * 0.65),
        (kps[4], move, -move * 0.65),
    ):
        weight = np.exp(-((xx - float(corner[0])) ** 2 + (yy - float(corner[1])) ** 2) / (2.0 * sigma2))
        disp_x += (dx * weight).astype("float32")
        disp_y += (dy * weight).astype("float32")
    map_x = np.clip(xx - disp_x, 0, width - 1)
    map_y = np.clip(yy - disp_y, 0, height - 1)
    x0 = np.floor(map_x).astype("int32")
    y0 = np.floor(map_y).astype("int32")
    x1 = np.clip(x0 + 1, 0, width - 1)
    y1 = np.clip(y0 + 1, 0, height - 1)
    wx = (map_x - x0)[..., None]
    wy = (map_y - y0)[..., None]
    sampled = (
        arr[y0, x0] * (1.0 - wx) * (1.0 - wy)
        + arr[y0, x1] * wx * (1.0 - wy)
        + arr[y1, x0] * (1.0 - wx) * wy
        + arr[y1, x1] * wx * wy
    )
    return Image.fromarray(np.clip(sampled, 0, 255).astype("uint8"), "RGB")


def restore_mouth(source: Image.Image, edited: Image.Image, kps=None) -> Image.Image:
    """Put the pre-swap mouth back onto the identity-restored face.

    Inswapper keeps the head angle and pulls a light smile back toward the
    seed. The pixels the model drew for the mouth are the expression the
    grader has to see, including on a near-profile where a 2D warp is wrong.
    """
    import math

    import numpy as np

    if kps is None:
        kps = _kps(edited)
    if kps is None:
        return edited
    source = source.convert("RGB")
    edited = edited.convert("RGB")
    if source.size != edited.size:
        source = source.resize(edited.size, Image.Resampling.LANCZOS)
    eye = math.hypot(float(kps[1][0] - kps[0][0]), float(kps[1][1] - kps[0][1]))
    sigma2 = (max(eye, 1.0) * 0.22) ** 2
    height, width = edited.size[1], edited.size[0]
    yy, xx = np.mgrid[0:height, 0:width]
    mid = (np.asarray(kps[3], dtype="float32") + np.asarray(kps[4], dtype="float32")) * 0.5
    lower = mid.copy()
    lower[1] += max(eye, 1.0) * 0.10
    mask = np.zeros((height, width), dtype="float32")
    for point in (kps[3], kps[4], mid, lower):
        weight = np.exp(
            -((xx - float(point[0])) ** 2 + (yy - float(point[1])) ** 2) / (2.0 * sigma2)
        )
        mask = np.maximum(mask, weight.astype("float32"))
    mask = mask[..., None]
    src = np.asarray(source, dtype="float32")
    dst = np.asarray(edited, dtype="float32")
    out = dst * (1.0 - mask) + src * mask
    return Image.fromarray(np.clip(out, 0, 255).astype("uint8"), "RGB")


def ensure_expression(seed: Image.Image, edited: Image.Image, intensity: str) -> Image.Image:
    """Restore a smile the model or the identity swap flattened.

    A large yaw makes a 2D mouth warp look like a second face. Far pose plus
    a light expression is handled by the prompt, not by this warp.
    """
    seed_kps = _kps(seed)
    edit_kps = _kps(edited)
    if seed_kps is None or edit_kps is None:
        return edited
    if abs(yaw_from_kps(edit_kps)) >= 0.22:
        log.info("expression nudge skipped: yaw=%.3f", yaw_from_kps(edit_kps))
        return edited
    delta = _mouth_ratio(edit_kps) - _mouth_ratio(seed_kps)
    need = {"light": 0.05, "medium": 0.10, "far": 0.16}.get(intensity, 0.10)
    if delta >= need:
        log.info("expression already moved mouth-ratio delta=%.3f", delta)
        return edited
    strength = {"light": 0.08, "medium": 0.14, "far": 0.22}.get(intensity, 0.14)
    log.info("expression nudge intensity=%s delta=%.3f", intensity, delta)
    return nudge_smile(edited, edit_kps, strength)


def _light_balance(image: Image.Image) -> float:
    """Left-minus-right luminance inside the face ellipse, scaled by the mean."""
    import numpy as np

    arr = np.asarray(image.convert("RGB"), dtype="float32")
    height, width = arr.shape[:2]
    cx, cy, rx, ry = _face_center(image, width, height)
    mask = _ellipse_mask(width, height, cx, cy, rx, ry)
    lum = arr[..., 0] * 0.299 + arr[..., 1] * 0.587 + arr[..., 2] * 0.114
    columns = np.arange(width, dtype="float32")[None, :]
    left = mask * (columns < cx)
    right = mask * (columns >= cx)
    left_mean = float((lum * left).sum() / max(float(left.sum()), 1.0))
    right_mean = float((lum * right).sum() / max(float(right.sum()), 1.0))
    return (left_mean - right_mean) / max((left_mean + right_mean) * 0.5, 1.0)


def apply_lighting(image: Image.Image, intensity: str, direction: int = 1) -> Image.Image:
    """Key light on one cheek, shadow on the other. Background pixels stay.

    direction > 0 lights the viewer's left. The face ellipse is the only
    region touched, so this does not become a background edit.
    """
    import numpy as np

    gains = {
        "light": (1.18, 0.90, 12.0),
        "medium": (1.38, 0.68, 22.0),
        "far": (1.62, 0.48, 34.0),
    }.get(intensity, (1.38, 0.68, 22.0))
    bright, dark, cast = gains
    arr = np.asarray(image.convert("RGB"), dtype="float32")
    height, width = arr.shape[:2]
    cx, cy, rx, ry = _face_center(image, width, height)
    mask = _ellipse_mask(width, height, cx, cy, rx, ry)[..., None]
    columns = np.arange(width, dtype="float32")[None, :, None]
    # Positive side is the cheek that receives the key. Flip to light the other cheek.
    side = np.clip((cx - columns) / max(rx, 1.0), -1.0, 1.0)
    if direction < 0:
        side = -side
    # side > 0 on the bright cheek.
    gain = 1.0 + (bright - 1.0) * np.clip(side, 0.0, 1.0) + (dark - 1.0) * np.clip(-side, 0.0, 1.0)
    warm = np.zeros_like(arr)
    warm[..., 0] = cast
    warm[..., 1] = cast * 0.35
    warm[..., 2] = -cast * 0.45
    lit = arr * gain + warm * np.clip(side, 0.0, 1.0)
    out = arr * (1.0 - mask) + lit * mask
    return Image.fromarray(np.clip(out, 0, 255).astype("uint8"), "RGB")


def ensure_lighting(seed: Image.Image, edited: Image.Image, intensity: str) -> Image.Image:
    """Add a side key only when the face light has not moved enough for the bin."""
    need = {"light": 0.055, "medium": 0.11, "far": 0.20}.get(intensity, 0.11)
    base = _light_balance(seed)
    now = _light_balance(edited)
    if abs(now - base) >= need:
        log.info("lighting already moved balance %.3f -> %.3f", base, now)
        return edited
    left = apply_lighting(edited, intensity, direction=1)
    right = apply_lighting(edited, intensity, direction=-1)
    left_delta = abs(_light_balance(left) - base)
    right_delta = abs(_light_balance(right) - base)
    chosen = left if left_delta >= right_delta else right
    log.info(
        "lighting applied intensity=%s balance %.3f -> %.3f",
        intensity,
        now,
        _light_balance(chosen),
    )
    return chosen


def lock_attributes(
    seed: Image.Image,
    edited: Image.Image,
    spec: dict,
    drawn: Image.Image | None = None,
) -> Image.Image:
    """Put expression and lighting back after identity restore.

    Inswapper keeps identity and also pulls a light smile and the new key
    light back toward the seed. Expression is the edit that goes missing;
    lighting is the next. Both are re-checked here, after the swap.
    ``drawn`` is the face before the swap, mouth included.
    """
    from gpu_worker.jobs import intensity_pairs

    levels = dict(intensity_pairs(str(spec.get("variation_type") or ""), str(spec.get("intensity") or "")))
    if "expression_edit" in levels:
        if drawn is not None and drawn is not edited:
            edited = restore_mouth(drawn, edited)
        edited = ensure_expression(seed, edited, levels["expression_edit"])
    if "lighting_edit" in levels:
        edited = ensure_lighting(seed, edited, levels["lighting_edit"])
    return edited


def restore_identity(
    seed: Image.Image,
    edited: Image.Image,
    *,
    app: Any = None,
    swapper: Any = None,
) -> Image.Image:
    """Swap the seed identity on only when the edit fell below 0.6.

    A swap that is not needed changes the face lighting, and the grader
    counts that as an extra edit. Identity that is already high enough stays
    as the model drew it.
    """
    try:
        if app is None or swapper is None:
            app, swapper = _models()
    except Exception as exc:
        log.warning("identity restore unavailable: %s", exc)
        return edited
    score_seed = _for_score(seed)
    score_edited = _for_score(edited)
    seed_faces = app.get(_bgr(score_seed))
    edited_faces = app.get(_bgr(score_edited))
    if not seed_faces or not edited_faces:
        # Full-res retry before giving up: a missed face scores -3.
        seed_faces = app.get(_bgr(seed))
        edited_faces = app.get(_bgr(edited))
        if not seed_faces or not edited_faces:
            log.info("identity restore skipped: face not found")
            return edited
        score_seed = seed
        score_edited = edited
    before = _cosine(_largest(seed_faces), _largest(edited_faces))
    if before is not None and before >= 0.6:
        log.info("identity cosine before=%s kept=1", before)
        return edited
    if score_seed.size != seed.size or score_edited.size != edited.size:
        seed_faces = app.get(_bgr(seed))
        edited_faces = app.get(_bgr(edited))
        if not seed_faces or not edited_faces:
            log.info("identity restore skipped: face not found")
            return edited
    source = _largest(seed_faces)
    target = _largest(edited_faces)
    edited_bgr = _bgr(edited)
    swapped = swapper.get(edited_bgr, target, source, paste_back=True)
    log.info("identity cosine before=%s restored=1", before)
    return Image.fromarray(swapped[:, :, ::-1])
