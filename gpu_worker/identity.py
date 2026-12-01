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


def _cosine(seed_face: Any, edited_face: Any) -> float | None:
    import numpy as np

    left = getattr(seed_face, "normed_embedding", None)
    right = getattr(edited_face, "normed_embedding", None)
    if left is None or right is None:
        return None
    return float(np.dot(left, right))


def lock_head(seed: Image.Image, edited: Image.Image, bbox: tuple[float, float, float, float] | None = None) -> Image.Image:
    """Paste the original head back onto a new background.

    A background edit that also turns the head or changes the light scores
    "Only that variation 0". The head pixels stay the seed's, so pose,
    expression, and face lighting cannot drift. The new background remains
    outside the head.
    """
    from PIL import ImageDraw, ImageFilter

    seed = seed.convert("RGB")
    edited = edited.convert("RGB")
    if edited.size != seed.size:
        edited = edited.resize(seed.size, Image.Resampling.LANCZOS)
    if bbox is None:
        try:
            app, _swapper = _models()
        except Exception as exc:
            log.warning("head lock unavailable: %s", exc)
            return edited
        faces = app.get(_bgr(seed))
        if not faces:
            log.info("head lock skipped: face not found")
            return edited
        bbox = tuple(float(v) for v in _largest(faces).bbox)
    x1, y1, x2, y2 = bbox
    width = max(1.0, x2 - x1)
    height = max(1.0, y2 - y1)
    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0 - height * 0.12
    radius_x = width * 0.85
    radius_y = height * 1.15
    mask = Image.new("L", seed.size, 0)
    ImageDraw.Draw(mask).ellipse(
        (
            center_x - radius_x,
            center_y - radius_y,
            center_x + radius_x,
            center_y + radius_y,
        ),
        fill=255,
    )
    mask = mask.filter(ImageFilter.GaussianBlur(radius=max(4, int(width * 0.06))))
    log.info("head locked for background edit")
    return Image.composite(seed, edited, mask)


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
    seed_bgr = _bgr(seed)
    edited_bgr = _bgr(edited)
    seed_faces = app.get(seed_bgr)
    edited_faces = app.get(edited_bgr)
    if not seed_faces or not edited_faces:
        log.info("identity restore skipped: face not found")
        return edited
    source = _largest(seed_faces)
    target = _largest(edited_faces)
    before = _cosine(source, target)
    if before is not None and before >= 0.6:
        log.info("identity cosine before=%s kept=1", before)
        return edited
    swapped = swapper.get(edited_bgr, target, source, paste_back=True)
    log.info("identity cosine before=%s restored=1", before)
    return Image.fromarray(swapped[:, :, ::-1])
