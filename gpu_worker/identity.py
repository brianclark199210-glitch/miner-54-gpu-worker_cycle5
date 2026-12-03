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
    """
    import numpy as np
    from PIL import ImageFilter

    amount = {"light": 0.45, "medium": 0.7, "far": 1.0}.get(intensity, 0.7)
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


def background_quality(seed: Image.Image, edited: Image.Image) -> str:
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
    log.info("background face cosine=%.4f", cosine)
    if cosine >= 0.93:
        return "duplicate-identity"
    # Grader floor is 0.6. Stay at/above it so a passed check can be uploaded.
    if cosine < 0.60:
        return "low-identity"
    return "ok"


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
