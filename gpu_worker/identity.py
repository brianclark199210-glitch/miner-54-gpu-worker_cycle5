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


def portrait_was_copied(seed: Image.Image, edited: Image.Image, limit: float = 8.0) -> bool:
    """True when the face and shirt are still the original pixels.

    A head pasted onto a new scene keeps that center almost unchanged and
    scores -5. A regenerated portrait of the same person moves those pixels.
    """
    import numpy as np

    seed = seed.convert("RGB")
    edited = edited.convert("RGB")
    if edited.size != seed.size:
        edited = edited.resize(seed.size, Image.Resampling.LANCZOS)
    width, height = seed.size
    box = (width // 4, height // 5, width * 3 // 4, height * 4 // 5)
    left = np.asarray(seed.crop(box), dtype="float32")
    right = np.asarray(edited.crop(box), dtype="float32")
    distance = float(np.abs(left - right).mean())
    log.info("background portrait pixel distance=%.1f", distance)
    return distance < limit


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
        log.info("identity restore skipped: face not found")
        return edited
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
