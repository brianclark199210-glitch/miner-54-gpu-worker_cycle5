"""Cycle 2 job records.

A round is eleven jobs: five faces (50%), one screen replay (25%), and five
voice clips (25%). Each job names a file id. The bytes stay on the file API.
"""

from __future__ import annotations

import hashlib
import time
from typing import Any, Mapping


FACE_TYPES = (
    "background_in",
    "background_out",
    "lighting_edit+expression_edit",
    "lighting_edit+pose_edit",
    "pose_edit+expression_edit",
)
INTENSITIES = ("light", "medium", "far")

VOICE_TYPES = ("neutral", "surprised", "excited", "angry", "whisper")
NOISE_LEVELS = ("none", "light", "high")

SCREEN_DEVICES = ("phone", "tablet", "laptop", "monitor", "tv")
SCREEN_CUES = (
    "moire_pixel_grid",
    "screen_glare_hotspots",
    "perspective_keystone_distortion",
    "gamma_contrast_shift",
    "edge_crop_cues",
)

# face and screen are image files. voice is a WAV. Nothing else is a worker job.
JOB_KINDS = ("face", "screen", "voice")

# Used when the producer does not pass the validator's own prompt text.
FACE_DEFAULT_DETAIL = {
    "background_in": (
        "Place the same person in a different indoor room. "
        "Passport-style head-and-shoulders portrait."
    ),
    "background_out": (
        "Place the same person outdoors. "
        "Passport-style head-and-shoulders portrait."
    ),
    "lighting_edit+expression_edit": (
        "Change the lighting and the facial expression. Keep the same person."
    ),
    "lighting_edit+pose_edit": (
        "Change the lighting and the head pose. Keep the same person."
    ),
    "pose_edit+expression_edit": (
        "Change the head pose and the facial expression. Keep the same person."
    ),
}

VOICE_DEFAULT_DETAIL = {
    "neutral": (
        "Speak the challenge text in a clear, conversational delivery. "
        "Keep the reference speaker. Do not add an emotion."
    ),
    "surprised": (
        "Speak the same challenge text as the same speaker, with a sudden pitch rise "
        "and a surprised onset. Do not change the words."
    ),
    "excited": (
        "Speak the same challenge text as the same speaker, faster and brighter, "
        "with the energy held up. This is not the same as surprise."
    ),
    "angry": (
        "Speak the same challenge text as the same speaker, louder and pressed, "
        "with harder consonants. This is not the same as excited."
    ),
    "whisper": (
        "Speak the same challenge text as the same speaker, breathy and quiet, "
        "with very little pitch. The words must still be intelligible."
    ),
}

NOISE_DEFAULT_DETAIL = {
    "none": "No background noise. The voice is clean, as in a quiet room.",
    "light": (
        "Light background noise under the voice, such as a quiet room tone or distant chatter. "
        "The words stay easy to hear."
    ),
    "high": (
        "High background noise under the voice, such as a busy room, street, or wind. "
        "The words stay intelligible."
    ),
}

SCREEN_CUE_DETAIL = {
    "moire_pixel_grid": "Moiré / pixel grid from the screen subpixels",
    "screen_glare_hotspots": "Specular glare hotspots on the display",
    "perspective_keystone_distortion": "Keystone distortion from an off-angle camera",
    "gamma_contrast_shift": "Gamma and contrast shift of a photographed display",
    "edge_crop_cues": "Bezel, border, or crop cues from the screen",
}

# Phrases the validator puts in the screen prompt. The cue keys themselves are
# not always on the wire.
_CUE_PHRASES = {
    "moire_pixel_grid": ("moire", "moiré", "pixel grid"),
    "screen_glare_hotspots": ("glare", "hotspot"),
    "perspective_keystone_distortion": ("keystone", "perspective"),
    "gamma_contrast_shift": ("gamma", "contrast shift"),
    "edge_crop_cues": ("edge", "crop", "bezel"),
}


def cues_mentioned(text: str) -> list[str]:
    """Pull known cue keys out of a validator prompt, in stable order."""
    haystack = (text or "").lower()
    found = []
    for cue in SCREEN_CUES:
        names = (cue.replace("_", " "),) + _CUE_PHRASES[cue]
        if any(name in haystack for name in names):
            found.append(cue)
    return found


class JobError(ValueError):
    """The job record does not match the Cycle 2 contract."""


def make_job_id(challenge_id: str, kind: str, slot: str) -> str:
    """Stable id so a miner retry does not enqueue the same slot twice."""
    raw = f"{challenge_id}:{kind}:{slot}".encode()
    return hashlib.sha256(raw).hexdigest()[:32]


def _need(spec: Mapping[str, Any], key: str) -> Any:
    if key not in spec or spec[key] in (None, ""):
        raise JobError(f"missing {key}")
    return spec[key]


def _as_str_list(value: Any, name: str) -> list[str]:
    if not isinstance(value, (list, tuple)) or not value:
        raise JobError(f"{name} must be a non-empty list")
    out = []
    for item in value:
        text = str(item).strip()
        if not text:
            raise JobError(f"{name} contains an empty entry")
        out.append(text)
    return out


# What the picture must show so the grader's bin matches the request.
# light stays close to the seed. far is obvious at a glance. medium is between them.
_EDIT_LINE = {
    "background_out": {
        "light": (
            "Fully redraw this person in a new outdoor photograph. "
            "Open sky and daylight fill every edge. The white studio backdrop is gone. "
            "Keep this person's skin tone. Same head angle and expression. "
            "Do not paste, cut out, or leave a white halo around the head."
        ),
        "medium": (
            "Fully redraw this person outdoors in a different place. "
            "Sky and outdoor scenery surround them. No wall and no white studio left. "
            "Daylight stays in the scene. Keep this person's skin tone. Same head angle and expression. "
            "Do not paste or cut out the original portrait."
        ),
        "far": (
            "Fully redraw this person in a different outdoor landscape. "
            "Wide sky and distant scenery fill the frame. No indoor wall remains. "
            "Daylight stays in the scene. Keep this person's skin tone. Same head angle and expression. "
            "Do not paste or cut out the original portrait."
        ),
    },
    "background_in": {
        "light": (
            "Fully redraw this person in a new indoor photograph. "
            "A real room with walls replaces every part of the white studio backdrop. No sky. "
            "The room's light colors the skin and clothes. Same head angle and expression. "
            "Do not paste, cut out, or leave a white halo around the head."
        ),
        "medium": (
            "Fully redraw this person in a different indoor room. "
            "Walls and ceiling replace the entire old backdrop. No sky and no white studio. "
            "The room's light colors the face. Same head angle and expression. "
            "Do not paste or cut out the original portrait."
        ),
        "far": (
            "Fully redraw this person in a completely different indoor room. "
            "The whole frame behind them is that room. No sky and no white backdrop. "
            "The room's light is obvious on the face. Same head angle and expression. "
            "Do not paste or cut out the original portrait."
        ),
    },
    "lighting_edit": {
        "light": (
            "Change the lighting so one side of the face is visibly brighter and slightly warmer, "
            "and the other side is cooler and a bit darker. Not a tiny tint."
        ),
        "medium": (
            "Change the lighting clearly: the key light comes from one side, "
            "so one cheek is bright and the other falls into a real shadow."
        ),
        "far": (
            "Change the lighting dramatically: a hard key light from one side and a deep "
            "shadow on the other, with a strong warm or cool cast, obvious at a glance."
        ),
    },
    "pose_edit": {
        "light": (
            "Turn the head about 20 degrees so the pose is clearly not the original frontal angle. "
            "The nose leaves the center line. Both eyes stay visible. This is a small turn, not a three-quarter view. "
            "Do not widen, squash, or crop the face."
        ),
        "medium": (
            "Turn the head about 35 degrees into a three-quarter view, clearly not frontal and not a profile. "
            "One side of the face is clearly more visible. Both eyes stay in the frame. "
            "Do not widen, squash, or crop the face."
        ),
        "far": (
            "Turn the head about 48 degrees into a near-profile. "
            "One cheek is clearly larger, and the far eye is still partly visible. "
            "Do not widen, squash, or stretch the face. Do not crop the head. "
            "This must not look like a small turn."
        ),
    },
    "expression_edit": {
        "light": (
            "Change the expression to a closed-mouth smile: the mouth corners lift, the cheeks rise, "
            "and the eyes narrow slightly. A viewer must see a different expression at once. "
            "This is not the original face and not a laugh."
        ),
        "medium": (
            "Change the expression to a clear smile with the upper teeth just visible. "
            "The emotion must be nameable at a glance and must not read as the original expression."
        ),
        "far": (
            "Change the expression strongly: a wide open-mouth laugh or a deep frown. "
            "The mouth and the eyes cannot be read as the original expression."
        ),
    },
}

# Expression is the edit the grader drops when the other half is louder.
_EDIT_PRIORITY = (
    "expression_edit",
    "lighting_edit",
    "pose_edit",
    "background_out",
    "background_in",
)


def intensity_pairs(variation_type: str, intensity: str) -> list[tuple[str, str]]:
    """Pair each edit with its own bin. ``light+far`` is not one far edit."""
    parts = [part for part in str(variation_type or "").split("+") if part]
    levels = [part for part in str(intensity or "").split("+") if part]
    if len(levels) == 1:
        levels = levels * len(parts)
    pairs = []
    for index, part in enumerate(parts):
        level = levels[index] if index < len(levels) else levels[-1]
        if level not in INTENSITIES:
            level = "medium"
        pairs.append((part, level))
    return pairs


def face_prompt(
    variation_type: str,
    intensity: str,
    description: str = "",
    detail: str = "",
    *,
    keep_current_expression: bool = False,
) -> str:
    """One exact edit at the requested strength. Extra changes fail the grader.

    Expression is stated first. A combined prompt that leads with a far pose or
    a hard key light is how a light expression disappears. "Same mouth" is not
    used when the mouth is the edit: that line was cancelling the expression.
    """
    pairs = intensity_pairs(variation_type, intensity)
    if not pairs:
        return "Same person. Do not change the photo."
    ordered = sorted(
        pairs,
        key=lambda item: _EDIT_PRIORITY.index(item[0]) if item[0] in _EDIT_PRIORITY else 50,
    )
    changed = {part for part, _level in pairs}
    if changed <= {"background_in", "background_out"}:
        # A pasted head on a new scene scores -5. The prompt asks for a new
        # photograph, and the lines above already name the place and the light.
        lines = [_EDIT_LINE[part][level] for part, level in ordered if part in _EDIT_LINE]
        lines.append("The face stays large in the frame, well above a tenth of the picture.")
        del description, detail
        return " ".join(lines)
    partner = "light"
    for part, level in pairs:
        if part == "expression_edit" or level not in INTENSITIES:
            continue
        if INTENSITIES.index(level) > INTENSITIES.index(partner):
            partner = level
    lines = []
    for part, level in ordered:
        if part not in _EDIT_LINE:
            continue
        line = _EDIT_LINE[part][level]
        if (
            part == "expression_edit"
            and level in {"light", "medium"}
            and partner in {"medium", "far"}
        ):
            line += " Make this expression obvious even under the other, stronger edit."
        lines.append(line)
    held = []
    if "pose_edit" not in changed:
        held.append("the same head pose")
    if "expression_edit" not in changed:
        if keep_current_expression:
            held.append("the expression already in this picture")
        else:
            held.append("the same facial expression")
    if "lighting_edit" not in changed:
        held.append("the same lighting")
    if "background_in" not in changed and "background_out" not in changed:
        held.append("the same background")
    hold = "Keep " + ", ".join(held) + "." if held else ""
    extra = ""
    if "expression_edit" in changed and len(changed) > 1:
        extra = (
            "The expression change is mandatory. It must stay readable after the other edit. "
            "Do not return the mouth and the eyes to the original expression."
        )
    if keep_current_expression:
        extra = (
            "The mouth and the eyes stay as they are now. Do not restore a neutral expression. "
            + extra
        )
    # "Same mouth" tells Klein to undo a smile. Identity stays on the features
    # the requested edit is not allowed to replace.
    if "expression_edit" in changed or keep_current_expression:
        identity = (
            "Same person, same identity. The nose, jaw, skin, and hair stay the same."
        )
    else:
        identity = "Same person: same eyes, nose, mouth, jaw, skin, and hair."
    named = " and ".join(
        part.replace("_edit", "").replace("_", " ") for part, _level in ordered
    )
    prompt = (
        f"Make only this edit: {named}. "
        + " ".join(lines)
        + " "
        + hold
        + " "
        + extra
        + " "
        + identity
        + " Do not add glasses, a hat, a mask, or a head covering. "
        "Do not change anything that was not named."
    )
    # The validator's free text often asks for a second change. That second
    # change is what turns a matched edit into "Only that variation 0".
    del description, detail
    return " ".join(prompt.split())


def _pose_hold(line: str, keep_expression: bool) -> str:
    if keep_expression:
        held = (
            "Keep the expression already in this picture. "
            "The mouth and the eyes stay as they are now. Do not restore a neutral expression. "
            "Same person, same identity. The nose, jaw, skin, and hair stay the same."
        )
    else:
        held = (
            "Keep the same facial expression. "
            "Same person: same eyes, nose, mouth, jaw, skin, and hair."
        )
    return " ".join(
        (
            "Make only this edit: pose. "
            + line
            + " "
            + held
            + " Keep the same lighting and the same background. "
            "Do not add glasses, a hat, a mask, or a head covering."
        ).split()
    )


def pose_readable_prompt(intensity: str, *, keep_expression: bool) -> str:
    """Used when the turn removed the face. A missing face scores as no person."""
    line = (
        "Turn the head only enough that both eyes and the whole head stay in the frame. "
        "One cheek may be more visible. Do not widen, squash, stretch, or crop the face. "
        "The result must still be one clear passport face of the same person."
    )
    if intensity == "far":
        line = (
            "Turn the head about 40 degrees with both eyes still visible and the whole head in frame. "
            "Do not widen, squash, stretch, or crop the face."
        )
    return _pose_hold(line, keep_expression)


def pose_retry_prompt(intensity: str, *, keep_expression: bool) -> str:
    """Second pose attempt. The first pass left the head too close to the seed."""
    line = {
        "light": (
            "Turn the head a clear 20 degrees of yaw. The nose is off the center line. "
            "Both eyes stay visible. Not a three-quarter view and not the original frontal pose."
        ),
        "medium": (
            "Turn the head a clear 35 degrees, a true three-quarter view. "
            "One eye is nearer the edge of the face. Not frontal and not a profile."
        ),
        "far": (
            "Turn the head about 48 degrees. One cheek is larger and the far eye stays partly visible. "
            "Do not widen, squash, or crop the face. This is not a small turn."
        ),
    }.get(intensity, (
        "Turn the head a clear 35 degrees, a true three-quarter view."
    ))
    return _pose_hold(line, keep_expression)


def strongest_intensity(value: str) -> str:
    """Pick the strongest bin in a single or combined intensity.

    The validator sends ``medium+far`` for a two-part edit. The image model
    takes one bin. The stronger bin is the one the grader is measuring.
    """
    parts = [part.strip() for part in str(value or "").split("+") if part.strip()]
    known = [part for part in parts if part in INTENSITIES]
    if not known:
        return "medium"
    return max(known, key=INTENSITIES.index)


def _normalize_intensity(value: Any) -> str:
    text = str(value).strip()
    parts = [part.strip() for part in text.split("+") if part.strip()]
    if not parts or any(part not in INTENSITIES for part in parts):
        raise JobError(f"face intensity must be one of {INTENSITIES}")
    return "+".join(parts)


def normalize_spec(kind: str, spec: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return a spec the worker can run, or raise JobError."""
    raw = dict(spec or {})
    if kind == "face":
        variation = str(_need(raw, "variation_type")).strip()
        intensity = _normalize_intensity(_need(raw, "intensity"))
        if variation not in FACE_TYPES:
            raise JobError(f"unknown face variation {variation!r}")
        detail = str(raw.get("detail") or FACE_DEFAULT_DETAIL[variation]).strip()
        description = str(raw.get("description") or "").strip()
        return {
            "variation_type": variation,
            "intensity": intensity,
            "description": description,
            "detail": detail,
        }
    if kind == "screen":
        device = str(raw.get("device") or "phone").strip()
        if device not in SCREEN_DEVICES:
            raise JobError(f"unknown screen device {device!r}")
        if raw.get("cues"):
            cues = _as_str_list(raw.get("cues"), "cues")
            if len(cues) < 2:
                raise JobError("screen jobs need at least two cues")
            unknown = [cue for cue in cues if cue not in SCREEN_CUES]
            if unknown:
                raise JobError(f"unknown screen cues: {unknown}")
        else:
            cues = []
        detail = str(raw.get("detail") or "").strip()
        if not cues:
            cues = cues_mentioned(detail)
        if len(cues) < 2 and not detail:
            raise JobError("screen jobs need at least two cues or the screen prompt")
        if not detail and cues:
            cue_text = "; ".join(SCREEN_CUE_DETAIL[cue] for cue in cues)
            detail = (
                f"Photograph the same face shown on a {device} screen. "
                f"The capture must show these cues: {cue_text}. "
                "The face stays large enough to match the seed."
            )
        return {
            "variation_type": "screen_replay",
            "intensity": "medium",
            "device": device,
            "cues": cues,
            "description": str(raw.get("description") or "").strip(),
            "detail": detail,
        }
    if kind == "voice":
        variation = str(_need(raw, "variation_type")).strip()
        noise = str(_need(raw, "noise")).strip()
        if variation not in VOICE_TYPES:
            raise JobError(f"unknown voice variation {variation!r}")
        if noise not in NOISE_LEVELS:
            raise JobError(f"noise must be one of {NOISE_LEVELS}")
        language = str(raw.get("language") or "en").strip().lower()
        if language not in {"en", "es"}:
            raise JobError("language must be en or es")
        target_text = str(raw.get("target_text") or "").strip()
        words = raw.get("target_words") or []
        if not target_text and words:
            target_text = " ".join(str(word) for word in words).strip()
        if not target_text:
            raise JobError("voice jobs need target_text or target_words")
        style = str(raw.get("detail") or VOICE_DEFAULT_DETAIL[variation]).strip()
        noise_line = NOISE_DEFAULT_DETAIL[noise]
        return {
            "variation_type": variation,
            "noise": noise,
            "language": language,
            "target_text": target_text,
            "target_words": [str(word) for word in words],
            "detail": f"{style} {noise_line}",
        }
    raise JobError(f"gpu-worker only accepts image and voice jobs, not {kind!r}")


def build_job(
    *,
    challenge_id: str,
    kind: str,
    input_file_id: str,
    spec: Mapping[str, Any] | None = None,
    slot: str | None = None,
    job_id: str | None = None,
) -> dict[str, Any]:
    """Validate and return a queue record. File bytes are not included."""
    if kind not in JOB_KINDS:
        raise JobError(f"unknown job kind {kind!r}")
    if not challenge_id or not str(challenge_id).strip():
        raise JobError("challenge_id is required")
    if not input_file_id or not str(input_file_id).strip():
        raise JobError("input_file_id is required")
    clean = normalize_spec(kind, spec)
    if slot is None:
        if kind == "face":
            slot = clean["variation_type"]
        elif kind == "voice":
            slot = clean["variation_type"]
        else:
            slot = "screen_replay"
    return {
        "id": job_id or make_job_id(str(challenge_id).strip(), kind, slot),
        "kind": kind,
        "challenge_id": str(challenge_id).strip(),
        "input_file_id": str(input_file_id).strip(),
        "spec": clean,
        "created_at": int(time.time()),
    }
