#!/usr/bin/env python3
"""Gen — images, edits, and short videos with local Draw Things models.

The engine behind server.py: turn argparse-style flags into a `Job`, then
render it (optionally reporting progress and accepting cancellation). It is a
library, not a command line tool.

The module imports only the standard library at startup. ``drawthings_py``,
Pillow, numpy, and imageio-ffmpeg are imported inside the functions that need
them, so ``--version``, ``--models``, ``--sizes``, and ``--dry-run`` answer in
a few milliseconds and work with the server offline.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import html
import json
import os
import random
import re
import shutil
import sys
import tempfile
import threading
import time
import unicodedata
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any, Callable, Sequence

VERSION = "2.3.0"

HERE = Path(__file__).resolve().parent
PRESETS = HERE / "presets"

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 7859
DEFAULT_TIMEOUT = 600
DEFAULT_VIDEO_TIMEOUT = 3600
DEFAULT_STRENGTH = 0.7
MAX_SEED = 2**32 - 1
MAX_PROMPT_BYTES = 32 * 1024
MAX_INPUT_BYTES = 64 * 1024 * 1024
MAX_COUNT = 4
MIN_DIM = 128
MAX_DIM = 2048
#: An upscale names an output resolution rather than a drawing canvas, so it
#: may finish above the generation cap; the engine takes any size in 64-pixel
#: blocks (65535 of them), so this is only a sanity guard, not a working limit.
MAX_UPSCALE_DIM = 16384
MAX_UPSCALE_FACTOR = 4.0
#: An explicit size can jump further than --upscale allows; still label it.
MAX_UPSCALE_STEP = 16
#: Past this the render is measured in minutes and RAM, so say so out loud.
LOUD_UPSCALE_DIM = 8192
#: Tiled renders corrupt the last row and column (a dark hairline); the save
#: pass copies the neighbouring line over it, which is invisible and exact.
TILED_EDGE_PX = 1
GRID = 64
MIN_FRAMES = 1
MAX_FRAMES = 362

#: Where renders go when there is no project folder to write into.
DEFAULT_OUTPUT_DIR = Path.home() / "Pictures" / "drawthings"

#: Exact sizes for a 1 MP image preset. The two numbers are a multiple of 64
#: and close to the requested shape; the model never has to do this arithmetic.
RATIOS: dict[str, tuple[int, int]] = {
    "16:9": (1344, 768),
    "4:3": (1280, 960),
    "3:2": (1152, 768),
    "1:1": (1024, 1024),
    "2:3": (768, 1152),
    "3:4": (960, 1280),
    "9:16": (768, 1344),
}

#: Video tiers are a fraction of the preset canvas area.
TIERS = {"draft": 0.4, "standard": 1.0, "hero": 2.0}

CONTROL_TYPES = ("depth", "pose", "scribble", "color", "shuffle", "custom")

MODELS: dict[str, dict[str, Any]] = {
    "klein4b": {
        "label": "FLUX.2 Klein 4B",
        "preset": "flux_2_klein_4b.json",
        "media": "image",
        "aliases": ("klein", "4b", "fast", "klein-4b"),
        "refs": 4,
        "init": True,
        "control": True,
        "negative": False,
        "note": "Default. Fastest, about 2s at 1024.",
        "turbo": "built-in",
        "use_when": "default, ~2 s - drafts, iteration, volume",
        "avoid": "fine detail",
        "prompt_gist": "novelist prose, 30-80 words, no tag lists",
        "prompt_style": (
            "Novelist prose, not tag lists: subject, then setting, details, "
            "lighting, atmosphere; front-load what matters most. 30-80 words "
            "for production work (10-30 for quick exploration). Describe the "
            "light source, direction and softness; end with 'Style: ... "
            "Mood: ...' for a consistent look. No negative prompts: describe "
            "what is there."
        ),
    },
    "klein9b": {
        "label": "FLUX.2 Klein 9B KV",
        "preset": "flux_2_klein_9b_kv.json",
        "media": "image",
        "aliases": ("9b", "kv"),
        "refs": 4,
        "init": True,
        "control": True,
        "negative": False,
        "note": "More detail, still 4 steps.",
        "turbo": "built-in",
        "use_when": "same 4-step speed, more detail - everyday stills",
        "avoid": "text-heavy layouts",
        "prompt_gist": "as klein4b; follows the structure more literally",
        "prompt_style": (
            "Same novelist prose as klein4b, with the best prompt "
            "understanding of the Klein pair: exact strings in quotes, hex "
            "colors and a closing 'Style: ... Mood: ...' land more reliably. "
            "No negative prompts."
        ),
    },
    "dev": {
        "label": "FLUX.2 dev",
        "preset": "flux_2_dev.json",
        "media": "image",
        "aliases": ("flux-dev", "flux2-dev", "quality", "hero", "best"),
        "refs": 6,
        "init": True,
        "control": True,
        "negative": False,
        "note": "Best detail, 28 steps, roughly a minute.",
        "use_when": (
            "~1 min, or 4 steps with turbo - finals, exact text, complex scenes"
        ),
        "avoid": "drafts and iteration",
        "prompt_gist": "as klein4b, plus camera/lens terms and quoted text",
        "prompt_style": (
            "Descriptive prose like klein4b with room for precision: camera "
            "and lens language ('shot on 35mm, f/1.8'), hex colors and JSON "
            "layouts work; put exact text in quotes near the front and keep "
            "strings short. No negative prompts."
        ),
    },
    "ernie": {
        "label": "ERNIE Image Base 1.0",
        "preset": "ernie_image_base.json",
        "media": "image",
        "aliases": ("ernie-base",),
        "refs": 0,
        "init": True,
        "control": True,
        "negative": True,
        "note": "Photographic alternative, 30 steps. Negative prompts work.",
        "use_when": "30 steps - text-dense layouts (posters, comics, UI), photoreal",
        "avoid": "short prompts - it reads them literally",
        "prompt_gist": "long structured description, all visible text quoted",
        "prompt_style": (
            "Long, structured, objective description of the finished frame: "
            "image type first, then subject and scene, composition, lighting, "
            "mood. Transcribe every visible string verbatim in quotes, in its "
            "own script; turn abstract ideas into concrete content. Upstream "
            "ships a prompt enhancer for exactly this; be that enhancer."
        ),
    },
    "qwen21": {
        "label": "Qwen Image 2.1",
        "preset": "qwen_image_2.1.json",
        "media": "image",
        "aliases": ("qwen21", "qwen2.1", "qwen-2.1", "qwen2-1", "qwen-edit"),
        "refs": 10,
        "init": True,
        "control": True,
        "negative": False,
        "rgba_input": True,
        "argb_output": True,
        "init_as_ref": True,
        "note": (
            "Generate or edit in one model; edits take --init as "
            "<Picture 1>, up to 10 references, native 2K. 40 steps."
        ),
        "use_when": "40 steps, slow first load - edits from up to 10 refs, 2K",
        "avoid": "fast drafts",
        "prompt_gist": "describe the finished frame; multi-image edits tag <image1>, <image2>",
        "prompt_style": (
            "Describe the finished frame as an observer: present tense, "
            "declarative, opening with medium, style, subject and background, "
            "then walking the frame region by region. No quality boosters "
            "('masterpiece', '8K' hurt). Text in quotes, original script. "
            "Edits name exactly what changes and what must stay; with several "
            "references address <image1>, <image2>... in order and say what "
            "each supplies."
        ),
    },
    "krea2": {
        "label": "Krea 2 Turbo",
        "preset": "krea_2_turbo.json",
        "media": "image",
        "aliases": ("krea", "krea-turbo", "krea2-turbo"),
        "refs": 0,
        "init": True,
        "control": False,
        "negative": False,
        "note": "Aesthetic, expressive style in 8 guidance-free steps.",
        "turbo": "built-in",
        "use_when": "8 steps - stylised/illustrative looks, exploration",
        "avoid": "photorealism and precise text",
        "prompt_gist": "10-30 words, style and palette first",
        "prompt_style": (
            "Short beats long: subject, style, palette and composition in "
            "10-30 words, style language early ('risograph print, limited "
            "palette'). Vague prompts explore a spread of looks; it is "
            "deliberately unopinionated, so push the look you want."
        ),
    },
    "krea2raw": {
        "label": "Krea 2 RAW",
        "preset": "krea_2_raw.json",
        "media": "image",
        "aliases": ("krea-raw", "krea2-raw", "raw"),
        "refs": 0,
        "init": True,
        "control": False,
        "negative": True,
        "note": (
            "Undistilled base, 52 steps. Add krea2-distill for 8-step "
            "Turbo behaviour."
        ),
        "use_when": "LoRA work on the raw base; krea2-distill makes it 8-step",
        "avoid": "fast drafts without the distill LoRA - use krea2 instead",
        "prompt_gist": "10-30 words, style and palette first",
        "prompt_style": (
            "Same short, style-first prose as krea2. Guidance is on here, so "
            "a negative prompt can help; keep it concrete rather than a pile "
            "of quality words. For inference, krea2-distill is the reason to "
            "pick this model."
        ),
    },
    "seedvr": {
        "label": "SeedVR2",
        "preset": "seedvr2.json",
        "media": "image",
        "aliases": ("seedvr2", "seedvr-2", "upscale", "upscaler", "restore"),
        "refs": 0,
        "init": True,
        "control": False,
        "negative": False,
        "prompt_optional": True,
        "upscale_only": True,
        "model_family": "seedvr2",
        "note": "One-step upscale and restore: --init plus 2x-4x, no prompt.",
        "turbo": "built-in",
        "use_when": "upscaling or restoring an existing image 2-4x, one step",
        "avoid": "text-to-image, edits, video",
        "prompt_gist": "no prompt - it restores the source instead",
        "prompt_style": (
            "Leave the prompt empty. Strength 1.0, one step and an output "
            "size are the whole recipe; text does not steer it. Keep the "
            "target close to the source aspect ratio so the whole frame is "
            "covered."
        ),
    },
    "h3": {
        "label": "MiniMax H3",
        "preset": "minimax_h3_fl2va.json",
        "media": "video",
        "aliases": ("minimax", "minimax-h3", "fl2va"),
        "refs": 1,
        "init": True,
        "control": False,
        "negative": False,
        "fps": 24,
        "note": "Video with audio. First frame, or first and last frame.",
        "use_when": "default video - synchronized audio, i2v and flf2v",
        "avoid": "reference-driven clips, see h3ref",
        "prompt_gist": "cinematic timeline prose with camera and sound",
        "prompt_style": (
            "One flowing cinematic paragraph over the timeline: style and "
            "medium first, then subjects, action, camera motion (type + "
            "amplitude + speed in plain English: 'the camera pushes in "
            "slowly'), then sound (ambience and non-diegetic music). Match "
            "prompt length to clip length. With a first frame, open from what "
            "is visible and describe what develops."
        ),
    },
    "h3ref": {
        "label": "MiniMax H3 [ref2va]",
        "preset": "minimax_h3_ref2va.json",
        "media": "video",
        "aliases": ("h3-ref", "ref2v", "minimax-ref"),
        "refs": 9,
        "init": False,
        "control": False,
        "negative": False,
        "fps": 24,
        "note": "Video from up to 9 reference images.",
        "use_when": "up to 9 reference images - character/scene consistency",
        "avoid": "first-frame control, see h3",
        "prompt_gist": "cinematic prose naming each reference's role",
        "prompt_style": (
            "Same cinematic timeline as h3, plus reference labels: name what "
            "each image supplies (<Subject 1>, <Picture 1>) once, then reuse "
            "the label; state each image's role explicitly. Generation "
            "prompts run 350-500 words."
        ),
    },
    "ltx": {
        "label": "LTX-2.3 22B distilled",
        "preset": "ltx_2_3_distilled.json",
        "media": "video",
        "aliases": ("ltx2", "ltx-distilled"),
        "refs": 0,
        "init": True,
        "control": False,
        "negative": False,
        "fps": 25,
        "note": "Fast video without references.",
        "turbo": "built-in",
        "use_when": "8 steps - fastest video drafts, no refs",
        "avoid": "reference-driven or final clips",
        "prompt_gist": "long chronological prose, length matched to the clip",
        "prompt_style": (
            "Long, detailed, chronological prose in one flowing paragraph, "
            "present tense: shot, scene (lighting, palette, texture), action, "
            "character (physical cues, not 'sad'), camera relative to the "
            "subject, then audio or dialogue in quotes. A thin prompt makes "
            "long clips rush."
        ),
    },
}

#: Tiers name a base model only. LoRAs stay opt-in, so `hero` keeps meaning
#: "28-step dev" unless a LoRA is named; then its preset supplies the recipe.
QUALITY = {
    "image": {"draft": "klein4b", "standard": "klein9b", "hero": "dev"},
    "video": {"draft": "ltx", "standard": "h3", "hero": "h3"},
}

ALIASES: dict[str, str] = {}
for _key, _entry in MODELS.items():
    ALIASES[_key] = _key
    for _alias in _entry["aliases"]:
        ALIASES[_alias] = _key

#: LoRAs worth naming. The registry is the curation layer, exactly like
#: ``MODELS`` above; ``preset`` points at a full Draw Things configuration in
#: ``presets/`` that replaces the base model's settings for that render, so the
#: step count, guidance and shift travel with the LoRA instead of being guessed.
#: A LoRA with no ``preset`` (h3-flf2v) only adds the adapter.
LORAS: dict[str, dict[str, Any]] = {
    "dev-turbo": {
        "label": "FLUX.2 dev Turbo",
        "file": "flux_2_dev_turbo_lora_f16.ckpt",
        "preset": "flux_2_dev_turbo.json",
        "turbo": True,
        "models": ("dev",),
        "aliases": ("devturbo", "flux-turbo", "flux-turbo-4step"),
        "weight": 1.0,
        "weight_range": (-1.5, 2.5),
        "note": "4 steps instead of 28; the guidance embed keeps the dev look.",
        "use_when": "dev quality at 4 steps - finals without the wait",
        "avoid": "combining with another speed LoRA",
        "prompt_gist": "same prompts as dev",
    },
    "qwen-lightning": {
        "label": "Qwen Image 2.1 Lightning",
        "file": "lightx2v_qwen_image_2.1_lightning_lora_f16.ckpt",
        "preset": "qwen_image_2.1_lightning.json",
        "turbo": True,
        "models": ("qwen21",),
        "aliases": ("qwen21-lightning", "lightning", "qwen-4step"),
        "weight": 1.0,
        "weight_range": (0.0, 2.0),
        "note": "4 steps instead of 40, guidance off and shift 3.",
        "use_when": "fast Qwen generations and edits - 4 steps",
        "avoid": "finals where 40 steps still wins",
        "prompt_gist": "same prompts as qwen21",
    },
    "h3-pdmd": {
        "label": "MiniMax H3 PDMD 4-NFE",
        "file": "pdmd_4nfe_lora_lora_f16.ckpt",
        "preset": "minimax_h3_pdmd_4nfe.json",
        "turbo": True,
        "models": ("h3", "h3ref"),
        "aliases": ("pdmd", "h3-4step", "h3-fast"),
        "weight": 1.0,
        "weight_range": (1.0, 1.0),
        "note": (
            "4 steps instead of 50. Trained on FL2VA, but the adapter also "
            "loads on Ref2VA (tested). Weight 1.0 only."
        ),
        "use_when": "fast H3 clips - 4 steps, h3 and h3ref",
        "avoid": "style steering - weight must stay 1.0",
        "prompt_gist": "same prompts as h3",
    },
    "h3-flf2v": {
        "label": "MiniMax H3 first/last frame",
        "file": "minimax_h3_flf2v_lora_v1_lora_f16.ckpt",
        "models": ("h3",),
        "aliases": ("flf2v", "first-last", "h3-keyframes"),
        "weight": 1.0,
        "weight_range": (0.0, 2.0),
        "note": (
            "Keyframe LoRA: pass --init as the first frame and --ref as the "
            "last. Sampling settings stay as h3."
        ),
        "use_when": "h3 flf2v clips - both ends pinned",
        "avoid": "text-to-video or ref2va; it does not change the step count",
        "prompt_gist": "same prompts as h3, describing the motion between both frames",
    },
    "krea2-distill": {
        "label": "Krea 2 Turbo Distill",
        "file": "thedivergentai_krea2_turbo_distill_8step_lora_lora_f16.ckpt",
        "preset": "krea_2_raw_turbo.json",
        "turbo": True,
        "models": ("krea2raw",),
        "aliases": ("krea-distill", "krea2-8step", "krea-raw-turbo"),
        "weight": 1.0,
        "weight_range": (0.0, 2.0),
        "note": (
            "Makes Krea 2 RAW behave like Turbo: 8 steps, guidance off. "
            "Redundant on krea2, which is already the Turbo checkpoint."
        ),
        "use_when": "8-step Turbo on the RAW base, e.g. after fine-tuning",
        "avoid": "krea2 (already Turbo); plain krea2raw (52 steps)",
        "prompt_gist": "same prompts as krea2",
    },
}

LORA_ALIASES: dict[str, str] = {}
LORA_FILES: dict[str, str] = {}
for _key, _entry in LORAS.items():
    LORA_ALIASES[_key] = _key
    LORA_ALIASES[_entry["label"].lower()] = _key
    LORA_FILES[Path(_entry["file"]).name.lower()] = _key
    for _alias in _entry["aliases"]:
        LORA_ALIASES[_alias] = _key

STOP_WORDS = {
    "a", "an", "the", "this", "that", "these", "those", "of", "in", "on",
    "at", "with", "and", "or", "for", "to", "from", "my", "our", "your",
}


# ---------------------------------------------------------------------------
# Errors and output
# ---------------------------------------------------------------------------


class GenError(Exception):
    """A failure the caller can report; ``fix`` is one concrete next step."""

    def __init__(self, message: str, fix: str | None = None) -> None:
        super().__init__(message)
        self.fix = fix


class UsageError(GenError):
    """The request itself is wrong."""


def sanitize(value: Any, limit: int = 300) -> str:
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", str(value))
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit]


def log(message: str) -> None:
    print(f"[gen] {sanitize(message, 500)}", file=sys.stderr, flush=True)


def fail(exc: GenError) -> dict[str, Any]:
    payload: dict[str, Any] = {"ok": False, "error": sanitize(exc)}
    if exc.fix:
        payload["fix"] = exc.fix
    return payload


# ---------------------------------------------------------------------------
# Data and settings
# ---------------------------------------------------------------------------


def load_preset_file(name: str) -> dict[str, Any]:
    path = PRESETS / name
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise GenError(f"Cannot read preset {name}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise GenError(f"Preset {name} is not valid JSON: {exc}") from exc
    configuration = data.get("configuration", data)
    if not isinstance(configuration, dict):
        raise GenError(f"Preset {name} does not contain a configuration object.")
    return dict(configuration)


def load_preset(key: str) -> dict[str, Any]:
    return load_preset_file(str(MODELS[key]["preset"]))


def load_lora_preset(name: str, model_key: str) -> dict[str, Any]:
    """Load a LoRA recipe as settings only; the chosen model stays put."""
    settings = load_preset_file(name)
    settings["model"] = str(load_preset(model_key).get("model") or "")
    return settings


def model_base(file_name: str) -> str:
    """``flux_2_klein_4b_q6p.ckpt`` -> ``flux_2_klein_4b``."""
    return re.sub(
        r"_(q\d+p|i\d+x|f16|bf16|f32)$", "", Path(file_name).stem
    ).lower()


def key_for_model(file_name: str | None) -> str | None:
    if not file_name:
        return None
    wanted = model_base(file_name)
    for key in MODELS:
        if model_base(str(load_preset(key).get("model") or "")) == wanted:
            return key
    return None


def resolve_installed(
    requested: str, files: Sequence[str], family: str | None = None
) -> str:
    """Pick an installed variant of the preset model (q6p, i8x, ...).

    ``family`` lets a preset name one variant while accepting whatever the
    server actually has: SeedVR2 ships as 3B and 7B, each in several
    quantizations, so any installed ``seedvr2_*`` file is good enough.
    """
    by_lower = {name.lower(): name for name in files}
    if requested.lower() in by_lower:
        return by_lower[requested.lower()]

    base = model_base(requested)
    candidates = [name for name in files if model_base(name) == base]
    if not candidates and family:
        candidates = [name for name in files if model_base(name).startswith(family)]
    if not candidates:
        wanted = family + " model" if family else f"model {Path(requested).name}"
        raise GenError(
            f"No {wanted} is installed on the Draw Things server.",
            fix="Download it in Draw Things, then retry.",
        )

    preference = ("i8x", "q6p", "q8p", "f16", "bf16", "f32")

    def rank(name: str) -> tuple[int, int, str]:
        match = re.search(r"_(q\d+p|i\d+x|f16|bf16|f32)$", Path(name).stem)
        suffix = match.group(1) if match else ""
        bigger = 0 if "7b" in model_base(name) else 1
        return (
            bigger,
            preference.index(suffix) if suffix in preference else 99,
            name,
        )

    return sorted(candidates, key=rank)[0]


def installed_files(info: Any) -> list[str]:
    models = getattr(info, "models", None) or []
    names = {item["file"] for item in models if isinstance(item, dict) and item.get("file")}
    names.update(name for name in getattr(info, "files", None) or [] if isinstance(name, str))
    return sorted(names, key=str.lower)


def installed_lora_files(info: Any) -> list[str]:
    return [
        str(item["file"])
        for item in getattr(info, "loras", None) or []
        if isinstance(item, dict) and item.get("file")
    ]


def uncurated_loras(info: Any) -> list[str]:
    curated = {str(entry["file"]).lower() for entry in LORAS.values()}
    return sorted(
        {name for name in installed_lora_files(info) if name.lower() not in curated},
        key=str.lower,
    )


def resolve_lora(name: str, info: Any) -> str:
    """Match a requested LoRA by file name or Draw Things display name."""
    entries = [
        item
        for item in getattr(info, "loras", None) or []
        if isinstance(item, dict) and item.get("file")
    ]
    wanted = name.lower()
    for item in entries:
        if str(item["file"]).lower() == wanted:
            return str(item["file"])
    for item in entries:
        if str(item.get("name") or "").lower() == wanted:
            return str(item["file"])
    installed = ", ".join(sorted(str(item["file"]) for item in entries))
    raise GenError(
        f"The LoRA {sanitize(name, 80)} is not installed on the Draw Things server.",
        fix=(
            f"Installed: {installed}. Drop it, or download it in Draw Things."
            if installed
            else "Download it in Draw Things, or drop the LoRA."
        ),
    )


def uncurated_models(info: Any) -> list[str]:
    """Model files on the server that no preset in MODELS covers."""
    curated = {
        model_base(str(load_preset(key).get("model") or "")) for key in MODELS
    }
    models = getattr(info, "models", None) or []
    names = {
        item["file"]
        for item in models
        if isinstance(item, dict) and item.get("file")
    }
    return sorted(
        {name for name in names if model_base(str(name)) not in curated},
        key=str.lower,
    )


def connection() -> tuple[str, int]:
    config = Path(os.environ.get("DRAWTHINGS_CONFIG", HERE / "config.env"))
    if config.is_file():
        try:
            lines = config.read_text(encoding="utf-8").splitlines()
        except OSError:
            lines = []
        for line in lines:
            text = line.strip()
            if not text or text.startswith("#") or "=" not in text:
                continue
            key, value = text.split("=", 1)
            key = key.strip()
            value = value.strip().strip("'\"")
            if key and key not in os.environ:
                os.environ[key] = value
    host = os.environ.get("DRAWTHINGS_HOST", "").strip() or DEFAULT_HOST
    try:
        port = int(os.environ.get("DRAWTHINGS_PORT", "") or DEFAULT_PORT)
    except ValueError as exc:
        raise UsageError("DRAWTHINGS_PORT must be a number.") from exc
    return host, port


# ---------------------------------------------------------------------------
# Sizes
# ---------------------------------------------------------------------------


def snap(value: float, limit: int = MAX_DIM) -> int:
    number = int(round(value / GRID) * GRID)
    return max(MIN_DIM, min(limit, number))


def validate_size(
    width: int, height: int, limit: int = MAX_DIM
) -> tuple[int, int]:
    for value, name in ((width, "width"), (height, "height")):
        if not MIN_DIM <= value <= limit:
            raise UsageError(
                f"{name} must be between {MIN_DIM} and {limit} pixels."
            )
        if value % GRID:
            raise UsageError(f"{name} must be a multiple of {GRID} (got {value}).")
    return width, height


def parse_exact(text: str) -> tuple[int, int] | None:
    match = re.fullmatch(r"(\d+)\s*[x:]\s*(\d+)", text)
    if match:
        return int(match.group(1)), int(match.group(2))
    match = re.fullmatch(r"(\d+)", text)
    if match:
        side = int(match.group(1))
        return side, side
    return None


def normalize_ratio(text: str) -> str:
    return text.strip().lower().replace("x", ":").replace(" ", "")


def ratio_value(ratio: str) -> float:
    width, height = (int(part) for part in ratio.split(":"))
    return width / height


def image_size(
    spec: str | None, settings: dict[str, Any], limit: int = MAX_DIM
) -> tuple[int, int]:
    if not spec:
        return validate_size(
            int(settings.get("width") or 1024),
            int(settings.get("height") or 1024),
            limit,
        )
    text = spec.strip().lower()
    if "@" in text:
        raise UsageError("Video tiers (@draft, @standard, @hero) do not apply to images.")
    ratio = normalize_ratio(text)
    if ratio in RATIOS:
        return RATIOS[ratio]
    exact = parse_exact(text)
    if exact:
        return validate_size(*exact, limit)
    raise UsageError(
        f"--size must be a ratio ({', '.join(RATIOS)}), WxH, or a single "
        f"side (got {sanitize(spec, 40)})."
    )


def parse_upscale(text: str) -> float:
    raw = text.strip().lower().rstrip("x")
    try:
        factor = float(raw)
    except ValueError as exc:
        raise UsageError(
            f"--upscale must be a number like 2 or 4 (got {sanitize(text, 20)})."
        ) from exc
    if not 1.0 < factor <= MAX_UPSCALE_FACTOR:
        raise UsageError(
            f"--upscale must be above 1 and at most {MAX_UPSCALE_FACTOR:g}."
        )
    return factor


def source_size(path: Path) -> tuple[int, int]:
    """Pixel size of an input image, without decoding it twice."""
    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - installed with the SDK
        raise GenError("Pillow is missing from the skill environment.") from exc
    try:
        with Image.open(path) as image:
            width, height = image.size
    except Exception as exc:
        raise UsageError(
            f"--init {path.name}: cannot read the image size ({sanitize(exc)})."
        ) from exc
    if width < 1 or height < 1:
        raise UsageError(f"--init {path.name} has no pixels.")
    return int(width), int(height)


def upscale_size(path: Path, factor: float) -> tuple[int, int]:
    """Output size for an upscale: the source times the factor, in blocks."""
    width, height = source_size(path)
    wanted = (round(width * factor), round(height * factor))
    if max(wanted) > MAX_UPSCALE_DIM:
        raise UsageError(
            f"{factor:g}x from {width}x{height} is "
            f"{wanted[0]}x{wanted[1]}, past the {MAX_UPSCALE_DIM}px guard."
        )
    target = validate_size(
        snap(wanted[0], MAX_UPSCALE_DIM),
        snap(wanted[1], MAX_UPSCALE_DIM),
        MAX_UPSCALE_DIM,
    )
    drift = abs((target[0] / target[1]) - (width / height)) / (width / height)
    if drift > 0.005:
        log(
            f"{width}x{height} does not land on {GRID}px blocks at {factor:g}x; "
            f"rendering {target[0]}x{target[1]}. SeedVR2 leaves any thin "
            "mismatch blank - pass --size for an exact frame."
        )
    return target


def video_size(
    spec: str | None, settings: dict[str, Any]
) -> tuple[int, int]:
    if not spec:
        return validate_size(
            int(settings.get("width") or 832), int(settings.get("height") or 512)
        )

    text = spec.strip().lower()
    tier = "standard"
    if "@" in text:
        text, tier = (part.strip() for part in text.split("@", 1))
    if tier not in TIERS:
        raise UsageError(
            "--size tier must be draft, standard, or hero (got "
            f"{sanitize(tier, 20)})."
        )

    ratio: str | None = None
    short: int | None = None
    if text in TIERS:
        tier = text
    elif text:
        normalized = normalize_ratio(text)
        if normalized in RATIOS:
            ratio = normalized
        elif text.isdigit():
            short = int(text)
        else:
            exact = parse_exact(text)
            if exact:
                if "@" in spec:
                    raise UsageError("Use either an exact size or @tier, not both.")
                return validate_size(*exact)
            raise UsageError(
                f"--size must be a ratio, WxH, a tier, or a short edge "
                f"(got {sanitize(spec, 40)})."
            )

    ratio = ratio or "16:9"
    base_width = int(settings.get("width") or 832)
    base_height = int(settings.get("height") or 512)

    if short is not None:
        if not MIN_DIM <= short <= MAX_DIM:
            raise UsageError(f"The short edge must be {MIN_DIM}-{MAX_DIM} px.")
        short = snap(short)
        value = ratio_value(ratio)
        if value >= 1:
            return validate_size(snap(short * value), short)
        return validate_size(short, snap(short / value))

    area = base_width * base_height * TIERS[tier]
    value = ratio_value(ratio)
    if value >= 1:
        width = snap((area * value) ** 0.5)
        return validate_size(width, snap(width / value))
    height = snap((area / value) ** 0.5)
    return validate_size(snap(height * value), height)


# ---------------------------------------------------------------------------
# Inputs, filenames, and output folders
# ---------------------------------------------------------------------------


def read_prompt(args: argparse.Namespace) -> str:
    """The prompt for this job; the client passes it directly."""
    return (args.prompt or "").replace("\x00", "").strip()


def image_path(raw: str, flag: str) -> Path:
    path = Path(raw).expanduser()
    try:
        info = path.stat()
    except OSError as exc:
        raise UsageError(f"{flag} {raw}: cannot read the image ({exc}).") from exc
    if not path.is_file():
        raise UsageError(f"{flag} {raw} is not a file.")
    if info.st_size > MAX_INPUT_BYTES:
        raise UsageError(f"{flag} {raw} is larger than 64 MiB.")
    return path.resolve()


def control_specs(values: Sequence[str]) -> tuple[tuple[Path, str], ...]:
    controls: list[tuple[Path, str]] = []
    seen: set[str] = set()
    for raw in values:
        if ":" not in raw:
            raise UsageError(
                "Use --control FILE:TYPE, for example --control pose.png:pose."
            )
        name, kind = raw.rsplit(":", 1)
        kind = kind.strip().lower()
        if kind not in CONTROL_TYPES:
            raise UsageError(
                f"Control type must be one of: {', '.join(CONTROL_TYPES)}."
            )
        if kind in seen:
            raise UsageError(f"Only one --control image per type ({kind}).")
        seen.add(kind)
        controls.append((image_path(name, "--control"), kind))
    return tuple(controls)


def slugify(prompt: str, limit: int = 24) -> str:
    text = (
        unicodedata.normalize("NFKD", prompt)
        .encode("ascii", "ignore")
        .decode("ascii")
        .lower()
    )
    words = re.findall(r"[a-z0-9]+", text)
    while words and words[0] in STOP_WORDS:
        words.pop(0)
    kept: list[str] = []
    for word in words:
        if len("_".join(kept + [word])) > limit:
            break
        kept.append(word)
    while kept and kept[-1] in STOP_WORDS:
        kept.pop()
    return "_".join(kept) or "image"


def short_stem(path: Path, limit: int = 20) -> str:
    """The tail of a filename, slugged: ``studio_portrait_0002.png`` stays
    readable after the date prefix rather than truncating at the first word."""
    words = re.findall(r"[a-z0-9]+", path.stem.lower())
    kept: list[str] = []
    for word in reversed(words):
        if kept and len("_".join([word, *kept])) > limit:
            break
        kept.insert(0, word)
    return "_".join(kept) or "image"


def upscale_slug(init: Path, width: int, height: int) -> str:
    """``portrait_0002_2x`` - the source, the factor, and nothing else."""
    stem = short_stem(init)
    try:
        source_width, source_height = source_size(init)
    except GenError:
        return stem
    factor = width / source_width if source_width else 0
    if (
        1 < factor <= MAX_UPSCALE_STEP
        and abs(factor - round(factor)) < 0.01
        and abs(height / source_height - factor) < 0.01
    ):
        return f"{stem}_{int(round(factor))}x"
    return f"{stem}_{width}x{height}"


def output_dir(
    raw: str | None, allow_outside: bool, project_root: str | None = None
) -> Path:
    """Resolve the output folder, never deriving it from an MCP cwd of "/"."""
    base = (
        Path(project_root).expanduser().resolve()
        if project_root
        else Path.cwd().resolve()
    )
    if str(base) == os.sep:
        base = None
    if raw:
        out = Path(raw).expanduser()
        if not out.is_absolute():
            if base is None:
                raise UsageError(
                    "--out must be absolute when there is no project folder."
                )
            out = base / out
    elif base is not None:
        out = base / "generated"
    else:
        out = DEFAULT_OUTPUT_DIR.expanduser()
    out = out.resolve()
    if not allow_outside:
        if base is None:
            raise UsageError(
                "No project folder is available. Pass an absolute --out and "
                "--allow-outside."
            )
        if not out.is_relative_to(base):
            raise UsageError(
                "--out must stay inside the project folder. Ask the user "
                "before writing elsewhere, then add --allow-outside."
            )
    if out.exists() and not out.is_dir():
        raise GenError(f"Output path is not a folder: {out}")
    return out


def task_folder(
    base: Path, explicit: str | None, prompt: str, inputs: Sequence[Path | None]
) -> str:
    """Pick the task folder for a render; "" means --out is already exact."""
    if explicit:
        raw = explicit.strip().strip("/")
        if (
            raw
            and os.sep not in raw
            and raw not in (".", "..")
            and (base / raw).is_dir()
        ):
            return raw
        name = slugify(explicit, 64)
        if (base / name).is_dir():
            return name
        if re.fullmatch(r"\d{4}_\d{2}_\d{2}_.+", name):
            return name
        return f"{date.today().strftime('%Y_%m_%d')}_{name}"
    root = base.resolve()
    for path in inputs:
        if path is None:
            continue
        try:
            relative = path.resolve().relative_to(root)
        except ValueError:
            continue
        if len(relative.parts) >= 2 and (root / relative.parts[0]).is_dir():
            return relative.parts[0]
    return f"{date.today().strftime('%Y_%m_%d')}_{slugify(prompt, 48)}"


def allocate(directory: Path, prefix: str, suffix: str = ".png") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for number in range(1, 10000):
        path = directory / f"{prefix}_{number:04d}{suffix}"
        try:
            with open(path, "xb"):
                pass
            return path
        except FileExistsError:
            continue
    raise GenError(f"Could not find a free filename for {prefix!r}.")


# ---------------------------------------------------------------------------
# The resolved job
# ---------------------------------------------------------------------------


@dataclass
class Job:
    mode: str
    media: str
    model: str
    settings: dict[str, Any]
    prompt: str
    negative: str | None
    seed: int
    width: int
    height: int
    count: int
    out_dir: Path
    slug: str
    refs: tuple[Path, ...] = ()
    init: Path | None = None
    controls: tuple[tuple[Path, str], ...] = ()
    strength: float | None = None
    loras: tuple[tuple[str, float], ...] = ()
    upscale: float | None = None
    repair_edges: bool = False
    hint: str | None = None
    fps: int | None = None
    frames: int | None = None
    master: bool = True
    timeout: float = DEFAULT_TIMEOUT
    source: Path | None = None
    task: str = ""


def infer_mode(job: Job) -> str:
    if job.media == "video":
        if job.init is not None and job.refs:
            return "flf2v"
        if job.init is not None:
            return "i2v"
        if job.refs:
            return "ref2v"
        return "t2v"
    if job.refs:
        return "ref2img"
    if job.init is not None and MODELS[job.model].get("upscale_only"):
        return "upscale"
    if job.init is not None:
        return "img2img"
    return "txt2img"


def select_model(
    args: argparse.Namespace, media: str, fallback: str | None
) -> tuple[str, dict[str, Any]]:
    """Resolve --quality / --model / fallback to a known model for this media."""
    if args.quality and args.model:
        raise UsageError("Use --quality or --model, not both.")
    if args.model:
        requested = args.model.strip().lower()
        key = ALIASES.get(requested) or ALIASES.get(requested.replace("_", "-"))
        if not key:
            raise UsageError(
                f"Unknown model {sanitize(args.model, 40)}. Use one of: "
                f"{', '.join(MODELS)}."
            )
        if MODELS[key]["media"] != media:
            raise UsageError(
                f"{key} makes {MODELS[key]['media']}s; this request is "
                f"{'a video' if media == 'video' else 'an image'}."
            )
        return key, MODELS[key]
    if args.quality:
        key = QUALITY[media][args.quality]
        return key, MODELS[key]
    if fallback:
        return fallback, MODELS[fallback]
    raise UsageError(f"No model for this {media}; pass --model.")


def resolve_loras(
    values: Sequence[str], model_key: str
) -> tuple[tuple[tuple[str, float], ...], str | None, str | None]:
    """Turn --lora values into (file, weight) pairs and a recipe preset.

    Curated names and aliases resolve to the installed file and can replace the
    base model's sampling settings; a bare file name keeps the old behaviour.
    Explicit --steps still wins, because build_job applies it afterwards.
    """
    resolved: list[tuple[str, float]] = []
    recipe: str | None = None
    recipe_label: str | None = None
    for raw in values:
        name, _, weight_text = raw.partition(":")
        name = name.strip()
        if not name:
            raise UsageError("--lora needs a name or file.")
        lookup = name.lower()
        key = LORA_ALIASES.get(lookup) or LORA_ALIASES.get(
            lookup.replace("_", "-")
        )
        if key is None:
            key = LORA_FILES.get(Path(name).name.lower())
        if key is None:
            try:
                weight = float(weight_text) if weight_text else 1.0
            except ValueError as exc:
                raise UsageError(
                    f"--lora weight must be a number: {raw}"
                ) from exc
            if not 0.0 <= weight <= 3.0:
                raise UsageError("--lora weight must be between 0.0 and 3.0.")
            resolved.append((name, weight))
            continue

        spec = LORAS[key]
        if model_key not in spec["models"]:
            labels = ", ".join(
                MODELS[item]["label"] for item in spec["models"] if item in MODELS
            )
            raise UsageError(
                f"{spec['label']} works with {labels}, not "
                f"{MODELS[model_key]['label']}.",
                fix=f"Use --model {spec['models'][0]} with --lora {key}, "
                f"or drop the LoRA.",
            )
        try:
            weight = (
                float(weight_text)
                if weight_text
                else float(spec.get("weight", 1.0))
            )
        except ValueError as exc:
            raise UsageError(
                f"{spec['label']} weight must be a number: {raw}"
            ) from exc
        low, high = (float(value) for value in spec.get("weight_range", (0.0, 3.0)))
        if not low <= weight <= high:
            if low == high:
                raise UsageError(
                    f"{spec['label']} must run at weight {low:g}; got {weight:g}.",
                    fix=f"Drop the weight: --lora {key}.",
                )
            raise UsageError(
                f"{spec['label']} weight must be between {low:g} and "
                f"{high:g}; got {weight:g}."
            )
        if any(file_name == spec["file"] for file_name, _ in resolved):
            raise UsageError(f"{spec['label']} was named twice.")
        preset = spec.get("preset")
        if preset:
            if recipe is not None and recipe != preset:
                raise UsageError(
                    f"{spec['label']} and {recipe_label} both change the "
                    "sampling recipe; use one per render.",
                    fix="Keep one speed LoRA and drop the other.",
                )
            recipe = str(preset)
            recipe_label = spec["label"]
        resolved.append((str(spec["file"]), weight))
    return tuple(resolved), recipe, recipe_label


def turbo_recipe(model_key: str) -> tuple[str | None, bool]:
    """Return (lora key, built-in) for this model's few-step recipe.

    ``built-in`` means the checkpoint is already distilled for few steps, so
    there is nothing to add; the Klein, Krea Turbo, LTX and SeedVR2 models are
    in that group. Otherwise a curated LoRA supplies the recipe.
    """
    for lora_key, entry in LORAS.items():
        if entry.get("turbo") and model_key in entry["models"]:
            return lora_key, False
    return None, MODELS[model_key].get("turbo") == "built-in"


def with_turbo(
    model_key: str,
    loras: Sequence[tuple[str, float]],
    settings: dict[str, Any],
) -> tuple[tuple[tuple[str, float], ...], dict[str, Any]]:
    """Add the model's few-step recipe, keeping style LoRAs.

    A built-in recipe is the checkpoint itself, so the settings stay put. A
    LoRA recipe replaces the sampling settings and refuses to sit next to a
    second recipe-changing LoRA; style adapters may stay.
    """
    turbo_key, built_in = turbo_recipe(model_key)
    label = MODELS[model_key]["label"]
    if not turbo_key:
        if built_in:
            log(f"{label} is already a few-step model; turbo changes nothing.")
        else:
            log(f"No turbo recipe for {label}; keeping its normal settings.")
        return tuple(loras), settings

    spec = LORAS[turbo_key]
    turbo_file = str(spec["file"])
    recipe_files = {
        str(entry["file"]) for entry in LORAS.values() if entry.get("preset")
    }
    other_recipes = [
        name for name, _ in loras if name in recipe_files and name != turbo_file
    ]
    if other_recipes:
        raise UsageError(
            f"Turbo uses {spec['label']}; it cannot be combined with "
            f"{other_recipes[0]}.",
            fix=f"Use --turbo alone, or pass --lora {turbo_key} plus your "
            "style LoRA.",
        )

    resolved = list(loras)
    preset = spec.get("preset")
    if preset:
        settings = load_lora_preset(str(preset), model_key)
    if turbo_file in [name for name, _ in resolved]:
        log(f"Turbo is already supplied by {turbo_key}.")
    else:
        resolved.append((turbo_file, float(spec.get("weight", 1.0))))
        log(f"Turbo: {spec['label']} at {settings.get('steps')} steps.")
    return tuple(resolved), settings


def fit_frames(value: int, key: str) -> int:
    if key == "ltx":
        value = max(9, min(257, value))
        return 8 * round((value - 1) / 8) + 1
    return max(MIN_FRAMES, min(MAX_FRAMES, value))


def choose_seed(value: int | None) -> int:
    if value is None:
        return random.SystemRandom().randint(1, MAX_SEED)
    if not 0 <= value <= MAX_SEED:
        raise UsageError(f"--seed must be between 0 and {MAX_SEED}.")
    return value


def check_inputs(
    entry: dict[str, Any],
    refs: Sequence[Path],
    init: Path | None,
    controls: Sequence[tuple[Path, str]],
    media: str,
    key: str,
) -> None:
    """Input rules a model imposes; shared by build_job and build_replay_job."""
    if len(refs) > int(entry["refs"]):
        raise UsageError(
            f"{entry['label']} accepts at most {entry['refs']} reference "
            f"image(s); got {len(refs)}."
        )
    if init is not None and not entry["init"]:
        raise UsageError(f"{entry['label']} does not take --init.")
    if entry.get("upscale_only") and init is None:
        raise UsageError(
            f"{entry['label']} upscales an existing image; pass --init."
        )
    if controls and not entry["control"]:
        raise UsageError(f"{entry['label']} does not take --control images.")
    if media == "video" and key == "h3ref" and not refs:
        raise UsageError("h3ref needs at least one --ref image.")
    if media == "video" and key == "h3" and refs and init is None:
        raise UsageError(
            "h3 uses a --ref as the last frame; add --init for the first frame."
        )


def force_upscale_settings(
    entry: dict[str, Any], settings: dict[str, Any], args: argparse.Namespace
) -> None:
    """SeedVR2 restores in one step at full strength; anything else degrades it."""
    if not entry.get("upscale_only"):
        return
    settings["steps"] = 1
    settings["strength"] = 1.0
    if args.steps not in (None, 1):
        log(f"{entry['label']} restores in one step; ignoring --steps.")
    if args.strength is not None and args.strength != 1.0:
        log(f"{entry['label']} restores at strength 1.0; ignoring --strength.")
    args.steps = None
    args.strength = None


def upscale_hint(
    entry: dict[str, Any],
    init: Path | None,
    width: int,
    height: int,
    strength: float | None,
) -> str | None:
    """Spot a hand-rolled upscale so the next pass can use the real one."""
    if init is None or strength is None or strength >= 0.6:
        return None
    if entry.get("upscale_only"):
        return None
    try:
        source_width, source_height = source_size(init)
    except GenError:
        return None
    for factor in (2, 3, 4):
        target = (
            snap(source_width * factor, MAX_UPSCALE_DIM),
            snap(source_height * factor, MAX_UPSCALE_DIM),
        )
        if (width, height) == target:
            return (
                f"{width}x{height} is exactly {factor}x the "
                f"{source_width}x{source_height} source. For a true upscale "
                f"pass upscale={factor} (SeedVR2, no prompt) instead of "
                "restyling at the larger size."
            )
    return None


def tiled(settings: dict[str, Any]) -> bool:
    return bool(
        settings.get("tiledDiffusion") or settings.get("tiledDecoding")
    )


def repair_tile_edges(path: Path, pixels: int = TILED_EDGE_PX) -> None:
    """Replace a corrupted outer line with its neighbour.

    A tiled render leaves the last row and column darker than the rest of the
    frame. The line next to it is clean, so copying it across removes the
    artefact without changing the image size or any real detail.
    """
    try:
        import numpy as np
        from PIL import Image, PngImagePlugin

        with Image.open(path) as image:
            info = {**dict(getattr(image, "text", None) or {}), **image.info}
            frame = image.convert("RGB")
        pixels_arr = np.asarray(frame, dtype=np.uint8).copy()
        changed = False
        for index in range(1, pixels + 1):
            for edge, neighbour in (
                (pixels_arr[:, -index], pixels_arr[:, -(index + 1)]),
                (pixels_arr[-index, :], pixels_arr[-(index + 1), :]),
            ):
                gap = np.abs(
                    edge.astype(np.int16) - neighbour.astype(np.int16)
                ).mean()
                if gap > 2:
                    edge[:] = neighbour
                    changed = True
        if changed:
            # Keep the PNG's own record: replay reads the config from it.
            pnginfo = PngImagePlugin.PngInfo()
            for key, value in info.items():
                if isinstance(value, str):
                    pnginfo.add_text(key, value)
                elif isinstance(value, bytes):
                    with contextlib.suppress(UnicodeDecodeError):
                        pnginfo.add_text(key, value.decode("utf-8"))
            exif = info.get("exif")
            Image.fromarray(pixels_arr).save(
                path,
                pnginfo=pnginfo,
                exif=exif if isinstance(exif, bytes) else None,
            )
    except Exception as exc:  # a repair must never lose a finished render
        log(f"Could not repair the tile edge: {sanitize(exc, 160)}")


def enable_tiling(settings: dict[str, Any]) -> None:
    """Large upscales decode and sample in tiles so they fit in memory."""
    settings.update(
        {
            "tiledDecoding": True,
            "decodingTileWidth": 768,
            "decodingTileHeight": 768,
            "decodingTileOverlap": 128,
            "tiledDiffusion": True,
            "diffusionTileWidth": 1024,
            "diffusionTileHeight": 1024,
            "diffusionTileOverlap": 128,
        }
    )
    log("The output is over 4 MP; tiling the upscale to stay inside memory.")


def resolve_strength(
    args: argparse.Namespace, init: Path | None, media: str, default: float | None
) -> float | None:
    if media == "video":
        if args.strength is not None:
            raise UsageError("--strength is image-only; --init is the first video frame.")
        return None
    if args.strength is not None:
        if init is None:
            raise UsageError("--strength only applies together with --init.")
        value = args.strength
    elif init is None:
        return None
    else:
        value = DEFAULT_STRENGTH if default is None else float(default)
    if not 0.0 <= value <= 1.0:
        raise UsageError("--strength must be between 0.0 and 1.0.")
    return value


def resolve_frames(
    args: argparse.Namespace,
    entry: dict[str, Any],
    settings: dict[str, Any],
    key: str,
    media: str,
    recorded_fps: Any = None,
    recorded_frames: Any = None,
) -> tuple[int | None, int | None]:
    if media != "video":
        if args.seconds is not None or args.frames is not None:
            raise UsageError("--seconds and --frames only apply to video.")
        return None, None
    if args.seconds is not None and args.frames is not None:
        raise UsageError("Use --seconds or --frames, not both.")
    fps = int(recorded_fps or entry.get("fps") or settings.get("fps") or 24)
    if args.frames is not None:
        return fps, fit_frames(args.frames, key)
    if args.seconds is not None:
        if not 0 < args.seconds <= 60:
            raise UsageError("--seconds must be between 0 and 60.")
        return fps, fit_frames(int(round(args.seconds * fps)), key)
    default = recorded_frames or settings.get("numFrames") or 49
    return fps, fit_frames(int(default), key)


def build_job(args: argparse.Namespace) -> Job:
    media = "video" if args.video else "image"
    if args.turbo and not args.model and not args.quality and not args.upscale:
        # Bare "turbo" means the best model at its few-step recipe; the default
        # Klein model is already few-step, so turbo there would be a no-op.
        args.quality = "hero"
    if args.upscale and not (args.model or args.quality):
        # An upscale with no model named means the upscaler, not a restyle.
        args.model = "seedvr"
    key, entry = select_model(args, media, "h3" if media == "video" else "klein4b")
    settings = load_preset(key)
    loras, lora_preset, lora_label = resolve_loras(args.lora or (), key)
    if lora_preset:
        settings = load_lora_preset(lora_preset, key)
        log(f"{lora_label}: using {settings.get('steps')} steps.")
    if args.turbo:
        loras, settings = with_turbo(key, loras, settings)

    prompt = read_prompt(args)
    if not prompt and not entry.get("prompt_optional"):
        raise UsageError("No prompt was supplied.")
    if len(prompt.encode("utf-8")) > MAX_PROMPT_BYTES:
        raise UsageError("The prompt is larger than 32 KiB.")

    upscale = parse_upscale(args.upscale) if args.upscale else None
    if upscale is not None and media == "video":
        raise UsageError("--upscale is image-only.")
    force_upscale_settings(entry, settings, args)

    refs = tuple(image_path(value, "--ref") for value in args.ref or ())
    init = image_path(args.init, "--init") if args.init else None
    if init is not None and entry.get("init_as_ref"):
        log(f"{entry['label']} edits from references; using --init as <Picture 1>.")
        refs = (init, *refs)
        init = None
        if args.strength is not None:
            log(f"{entry['label']} ignores --strength; dropping it.")
            args.strength = None
    controls = control_specs(args.control or ())
    if upscale is not None:
        if init is None:
            raise UsageError(
                "--upscale needs --init: it enlarges an existing image."
            )
        if args.size:
            raise UsageError("Use --upscale or --size, not both.")
    check_inputs(entry, refs, init, controls, media, key)

    if args.h264 and media == "image":
        raise UsageError("--h264 only applies to video.")

    if media == "image":
        if upscale is not None:
            width, height = upscale_size(init, upscale)
        elif entry.get("upscale_only") and init is not None and not args.size:
            upscale = 2.0
            width, height = upscale_size(init, upscale)
            log(f"No --upscale given; rendering {width}x{height}.")
        else:
            width, height = image_size(
                args.size,
                settings,
                MAX_UPSCALE_DIM if entry.get("upscale_only") else MAX_DIM,
            )
        count = 1 if args.count is None else args.count
        if not 1 <= count <= MAX_COUNT:
            raise UsageError(f"--count must be between 1 and {MAX_COUNT}.")
        if entry.get("upscale_only") and count != 1:
            raise UsageError(
                f"{entry['label']} upscales one image per run; drop --count."
            )
    else:
        width, height = video_size(args.size, settings)
        count = 1
        if args.count is not None and args.count != 1:
            raise UsageError("Video renders one clip per run; --count is image-only.")

    if media == "image" and entry.get("upscale_only") and init is not None:
        source_width, source_height = source_size(init)
        if upscale is None and source_width and source_height:
            ratio = width / source_width
            if (
                1 < ratio <= MAX_UPSCALE_STEP
                and abs(ratio - round(ratio)) < 0.01
                and abs(height / source_height - ratio) < 0.01
            ):
                upscale = float(int(round(ratio)))
        drift = abs((width / height) - (source_width / source_height)) / (
            source_width / source_height
        )
        if drift > 0.02:
            log(
                f"The target {width}x{height} does not match the source aspect "
                f"({source_width}x{source_height}); SeedVR2 leaves the "
                "mismatched strip blank."
            )

    if args.steps is not None:
        if args.steps < 1:
            raise UsageError("--steps must be at least 1.")
        settings["steps"] = args.steps

    strength = resolve_strength(
        args, init, media, 1.0 if entry.get("upscale_only") else None
    )
    hint = (
        upscale_hint(entry, init, width, height, strength)
        if media == "image"
        else None
    )
    fps, frames = resolve_frames(args, entry, settings, key, media)
    if media == "image" and width * height > 4 * 1024 * 1024:
        enable_tiling(settings)
    if media == "image" and max(width, height) > LOUD_UPSCALE_DIM:
        log(
            f"{width}x{height} is a lot of pixels; this render will take "
            "minutes and a large amount of memory."
        )

    negative = (args.negative or "").strip()
    if negative and not entry["negative"]:
        log(f"{entry['label']} ignores negative prompts; dropping --negative.")
        negative = ""

    base_dir = output_dir(args.out, args.allow_outside, args.project_root)
    inputs = (init, *refs, *(path for path, _ in controls))
    label = prompt or (f"{init.stem} upscale" if init is not None else "")
    task = "" if args.out else task_folder(base_dir, args.task, label, inputs)
    slug = (
        upscale_slug(init, width, height)
        if entry.get("upscale_only") and init is not None
        else slugify(prompt)
    )
    job = Job(
        mode="",
        media=media,
        model=key,
        settings=settings,
        prompt=prompt,
        negative=negative or None,
        seed=choose_seed(args.seed),
        width=width,
        height=height,
        count=count,
        out_dir=base_dir / task if task else base_dir,
        slug=slug,
        refs=refs,
        init=init,
        controls=controls,
        strength=strength,
        loras=loras,
        upscale=upscale,
        repair_edges=tiled(settings),
        hint=hint,
        fps=fps,
        frames=frames,
        master=not args.h264,
        timeout=args.timeout
        or (DEFAULT_VIDEO_TIMEOUT if media == "video" else DEFAULT_TIMEOUT),
        task=task,
    )
    job.mode = infer_mode(job)
    return job


# ---------------------------------------------------------------------------
# Replay: the PNG's own XMP is the job record
# ---------------------------------------------------------------------------


def read_xmp(path: Path) -> dict[str, Any]:
    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - installed with the SDK
        raise GenError("Pillow is missing from the skill environment.") from exc

    try:
        info = Image.open(path).info
    except OSError as exc:
        raise GenError(f"Could not read {path.name}: {exc}") from exc
    raw = info.get("xmp") or info.get("XML:com.adobe.xmp")
    if not raw:
        raise GenError(
            f"{path.name} has no Draw Things metadata; it was stripped or not "
            "made by this tool.",
            fix="Pass the original image, or re-run the prompt.",
        )
    text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
    match = re.search(
        r"<exif:UserComment>.*?<rdf:li[^>]*>(.*?)</rdf:li>", text, re.S
    )
    if not match:
        raise GenError(f"{path.name} has no Draw Things settings in its XMP.")
    try:
        payload = json.loads(html.unescape(match.group(1).strip()))
    except json.JSONDecodeError as exc:
        raise GenError(f"{path.name} has unreadable Draw Things settings.") from exc
    settings = payload.get("v2")
    if not isinstance(settings, dict):
        raise GenError(f"{path.name} does not contain a v2 Draw Things config.")
    return {
        "prompt": payload.get("c") or "",
        "negative": payload.get("uc") or "",
        "settings": settings,
        "seed": settings.get("seed"),
        "width": settings.get("width"),
        "height": settings.get("height"),
        "model_file": settings.get("model"),
        "fps": settings.get("fps"),
        "frames": settings.get("numFrames") or settings.get("num_frames"),
    }


def read_source(path: Path) -> dict[str, Any]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise GenError(f"Could not read the job record {path.name}: {exc}") from exc
        if not isinstance(data, dict):
            raise GenError(f"{path.name} is not a job record.")
        return data

    if suffix in {".mp4", ".mov"}:
        sidecar = path.with_suffix(".json")
        if not sidecar.is_file():
            raise GenError(
                f"{path.name} has no job record next to it ({sidecar.name}).",
                fix="Replay the video's .json record instead.",
            )
        return read_source(sidecar)

    if suffix not in {".png", ".jpg", ".jpeg", ".webp"}:
        raise GenError(f"Cannot replay {path.name}; use a PNG or a .json record.")

    embedded = read_record(path)
    if embedded is not None:
        return embedded

    xmp = read_xmp(path)
    record = {
        "version": VERSION,
        "mode": "",
        "media": "image",
        "model": key_for_model(xmp.get("model_file")),
        "prompt": xmp["prompt"],
        "negative": xmp["negative"],
        "seed": xmp["seed"],
        "width": xmp["width"],
        "height": xmp["height"],
        "settings": xmp["settings"],
        "fps": xmp.get("fps"),
        "frames": xmp.get("frames"),
    }

    sidecar = path.with_suffix(".json")
    if sidecar.is_file():
        try:
            extra = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            extra = {}
        if isinstance(extra, dict):
            for field in (
                "init",
                "refs",
                "controls",
                "strength",
                "upscale",
                "count",
                "master",
            ):
                if field in extra and field not in record:
                    record[field] = extra[field]
    return record


def build_replay_job(args: argparse.Namespace, prompt: str) -> Job:
    source = Path(args.replay).expanduser()
    if not source.is_absolute():
        source = (Path.cwd() / source).resolve()
    if not source.is_file():
        raise UsageError(f"--from {args.replay} is not a file.")
    record = read_source(source)

    record_settings = record.get("settings")
    source_key = record.get("model") or (
        key_for_model(record_settings.get("model"))
        if isinstance(record_settings, dict)
        else None
    )
    source_key = source_key if source_key in MODELS else None
    source_media = MODELS[source_key]["media"] if source_key else record.get("media", "image")
    if source_media not in {"image", "video"}:
        raise GenError(f"{source.name} does not say whether it is an image or a video.")
    if args.video and source_media != "video":
        raise UsageError("--video does not apply to a recorded image.")
    if args.upscale:
        raise UsageError(
            "--upscale applies to transform, not replay; pass it there."
        )

    if not source_key and not args.model and not args.quality:
        raise UsageError(
            f"{source.name} does not name a known model; pass --model.",
            fix="For example: --model klein4b.",
        )
    key, entry = select_model(args, source_media, source_key)
    media = entry["media"]
    if args.h264 and media == "image":
        raise UsageError("--h264 only applies to video.")
    if args.strength is not None and media == "video":
        raise UsageError("--strength is image-only; --init is the first video frame.")
    if args.count is not None and media == "video" and args.count != 1:
        raise UsageError("Video renders one clip per run; --count is image-only.")
    source_settings = record.get("settings")
    same_model = (
        isinstance(source_settings, dict)
        and key_for_model(str(source_settings.get("model") or "")) == key
    )
    settings = dict(source_settings) if same_model else load_preset(key)
    force_upscale_settings(entry, settings, args)

    loras: list[tuple[str, float]] = []
    if same_model:
        raw_loras = record.get("loras")
        if raw_loras is None and isinstance(source_settings, dict):
            raw_loras = source_settings.get("loras")
        for item in raw_loras or []:
            if isinstance(item, dict) and item.get("file"):
                loras.append((str(item["file"]), float(item.get("weight", 1.0))))
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                loras.append((str(item[0]), float(item[1])))

    if args.turbo:
        loras, settings = with_turbo(key, loras, settings)

    if args.size:
        width, height = (
            image_size(
                args.size,
                settings,
                MAX_UPSCALE_DIM if entry.get("upscale_only") else MAX_DIM,
            )
            if media == "image"
            else video_size(args.size, settings)
        )
    else:
        try:
            width = int(record.get("width") or settings.get("width") or 0)
            height = int(record.get("height") or settings.get("height") or 0)
        except (TypeError, ValueError) as exc:
            raise GenError(f"{source.name} has no usable size.") from exc
        width, height = validate_size(width, height)

    refs_raw = record.get("refs") or []
    if isinstance(refs_raw, str):
        refs_raw = [refs_raw]
    refs = tuple(Path(value).expanduser() for value in refs_raw if value)
    init_raw = record.get("init")
    init = Path(init_raw).expanduser() if init_raw else None
    controls_raw = record.get("controls") or []
    controls: list[tuple[Path, str]] = []
    for item in controls_raw:
        if isinstance(item, list) and len(item) == 2:
            controls.append((Path(item[0]).expanduser(), str(item[1])))
        elif isinstance(item, str) and ":" in item:
            name, kind = item.rsplit(":", 1)
            controls.append((Path(name).expanduser(), kind))

    if args.init or args.ref or args.control:
        refs = tuple(image_path(value, "--ref") for value in args.ref or ())
        init = image_path(args.init, "--init") if args.init else None
        controls = list(control_specs(args.control or ()))

    for label, path in [("--init", init), *[("--ref", path) for path in refs]]:
        if path is not None and not path.is_file():
            raise GenError(
                f"The recorded input {path} is missing.",
                fix=f"Put the file back, or pass a new {label}.",
            )
    for path, _ in controls:
        if not path.is_file():
            raise GenError(f"The recorded control image {path} is missing.")

    check_inputs(entry, refs, init, controls, media, key)

    count = record.get("count") or 1
    if args.count is not None:
        count = args.count
    if media == "video":
        count = 1
    if not 1 <= int(count) <= MAX_COUNT:
        raise UsageError(f"--count must be between 1 and {MAX_COUNT}.")

    strength = resolve_strength(
        args,
        init,
        media,
        1.0 if entry.get("upscale_only") else record.get("strength"),
    )
    fps, frames = resolve_frames(
        args, entry, settings, key, media, record.get("fps"), record.get("frames")
    )

    negative = args.negative if args.negative is not None else record.get("negative")
    if negative and not entry["negative"]:
        log(f"{entry['label']} ignores negative prompts; dropping it.")
        negative = None

    if args.steps is not None:
        if args.steps < 1:
            raise UsageError("--steps must be at least 1.")
        settings["steps"] = args.steps

    text = prompt or str(record.get("prompt") or "")
    if not text and not entry.get("prompt_optional"):
        raise UsageError(f"{source.name} has no prompt; pass one to replay it.")
    if len(text.encode("utf-8")) > MAX_PROMPT_BYTES:
        raise UsageError("The prompt is larger than 32 KiB.")

    master = record.get("master")
    if args.h264:
        master = False
    elif master is None:
        master = True

    base_dir = output_dir(args.out, args.allow_outside, args.project_root)
    inputs = (source, init, *refs, *(path for path, _ in controls))
    label = text or (f"{init.stem} upscale" if init is not None else "")
    task = "" if args.out else task_folder(base_dir, args.task, label, inputs)
    job = Job(
        mode="",
        media=media,
        model=key,
        settings=settings,
        prompt=text,
        negative=str(negative) if negative else None,
        seed=choose_seed(args.seed if args.seed is not None else record.get("seed")),
        width=width,
        height=height,
        count=int(count),
        out_dir=base_dir / task if task else base_dir,
        slug=(
            upscale_slug(init, width, height)
            if entry.get("upscale_only") and init is not None
            else slugify(text)
        ),
        refs=refs,
        init=init,
        controls=tuple(controls),
        strength=strength,
        loras=tuple(loras),
        upscale=(
            float(record["upscale"]) if record.get("upscale") else None
        ),
        repair_edges=tiled(settings),
        fps=fps,
        frames=frames,
        master=bool(master),
        timeout=args.timeout
        or (DEFAULT_VIDEO_TIMEOUT if media == "video" else DEFAULT_TIMEOUT),
        source=source,
        task=task,
    )
    job.mode = infer_mode(job)
    return job


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


def job_report(job: Job) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "ok": True,
        "dry_run": True,
        "mode": job.mode,
        "media": job.media,
        "model": job.model,
        "size": f"{job.width}x{job.height}",
        "steps": job.settings.get("steps"),
        "seed": job.seed,
        "count": job.count,
        "upscale": job.upscale,
        "hint": job.hint,
        "out": str(job.out_dir),
        "task": job.task or None,
        "inputs": {
            "init": str(job.init) if job.init else None,
            "refs": [str(path) for path in job.refs],
            "controls": [f"{path}:{kind}" for path, kind in job.controls],
        },
        "loras": [f"{name}@{weight:g}" for name, weight in job.loras],
    }
    if job.media == "video":
        payload.update(
            fps=job.fps,
            frames=job.frames,
            duration_s=round((job.frames or 0) / (job.fps or 24), 2),
            video_format="prores4444" if job.master else "h264",
        )
    if job.source:
        payload["from"] = str(job.source)
    return payload


def loras_report() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key, entry in LORAS.items():
        settings = (
            load_preset_file(str(entry["preset"])) if entry.get("preset") else {}
        )
        rows.append(
            {
                "key": key,
                "label": entry["label"],
                "file": entry["file"],
                "models": list(entry["models"]),
                "aliases": list(entry["aliases"]),
                "weight": entry.get("weight", 1.0),
                "weight_range": list(entry.get("weight_range", (0.0, 3.0))),
                "recipe": bool(entry.get("preset")),
                "turbo": bool(entry.get("turbo")),
                "settings": {
                    field: settings[field]
                    for field in ("steps", "guidanceScale", "shift", "sampler")
                    if field in settings
                },
                "note": entry["note"],
                "use_when": entry["use_when"],
                "avoid": entry["avoid"],
                "prompt_gist": entry["prompt_gist"],
            }
        )
    return rows


def models_report() -> dict[str, Any]:
    models = []
    for key, entry in MODELS.items():
        settings = load_preset(key)
        turbo_key, built_in = turbo_recipe(key)
        models.append(
            {
                "key": key,
                "label": entry["label"],
                "media": entry["media"],
                "aliases": list(entry["aliases"]),
                "preset": entry["preset"],
                "width": (
                    settings.get("width")
                    or (832 if entry["media"] == "video" else 1024)
                ),
                "height": (
                    settings.get("height")
                    or (512 if entry["media"] == "video" else 1024)
                ),
                "steps": settings.get("steps"),
                "refs_max": entry["refs"],
                "init": entry["init"],
                "control": entry["control"],
                "negative": entry["negative"],
                "prompt_optional": bool(entry.get("prompt_optional")),
                "upscale_only": bool(entry.get("upscale_only")),
                "fps": entry.get("fps"),
                "note": entry["note"],
                "use_when": entry["use_when"],
                "avoid": entry["avoid"],
                "prompt_gist": entry["prompt_gist"],
                "prompt_style": entry["prompt_style"],
                "turbo": turbo_key or ("built-in" if built_in else None),
                "loras": [
                    lora_key
                    for lora_key, lora in LORAS.items()
                    if key in lora["models"]
                ],
            }
        )
    return {
        "ok": True,
        "default": "klein4b",
        "models": models,
        "loras": loras_report(),
    }


def sizes_report() -> dict[str, Any]:
    video: dict[str, Any] = {}
    for key, entry in MODELS.items():
        if entry["media"] != "video":
            continue
        settings = load_preset(key)
        video[key] = {
            tier: {
                ratio: list(video_size(f"{ratio}@{tier}", settings))
                for ratio in RATIOS
            }
            for tier in TIERS
        }
    return {
        "ok": True,
        "image": {ratio: list(size) for ratio, size in RATIOS.items()},
        "video": video,
    }


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def find_ffmpeg() -> str | None:
    override = os.environ.get("IMAGEIO_FFMPEG_EXE", "").strip()
    if override and Path(override).is_file():
        return override
    found = shutil.which("ffmpeg")
    if found:
        return found
    for candidate in (
        "~/.local/bin/ffmpeg",
        "/opt/homebrew/bin/ffmpeg",
        "/usr/local/bin/ffmpeg",
        "/Applications/ffmpeg",
    ):
        path = Path(candidate).expanduser()
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def require_ffmpeg() -> str:
    path = find_ffmpeg()
    if not path:
        raise GenError(
            "Video export needs an ffmpeg executable, and none was found.",
            fix="Put ffmpeg on PATH or at ~/.local/bin/ffmpeg. Image jobs still work.",
        )
    os.environ.setdefault("IMAGEIO_FFMPEG_EXE", path)
    return path


def video_profile(master: bool) -> dict[str, Any]:
    if master:
        return {
            "suffix": ".mov",
            "codec": "prores_ks",
            "pix_fmt_out": "yuva444p10le",
            "output_params": ("-profile:v", "4444", "-vendor", "apl0"),
            "audio_codec": "pcm_s16le",
            "quality": None,
            "label": "ProRes 4444",
        }
    return {
        "suffix": ".mp4",
        "codec": "libx264",
        "pix_fmt_out": "yuv420p",
        "output_params": (),
        "audio_codec": "aac",
        "quality": 8,
        "label": "H.264",
    }


def opaque_rgba(path: Path) -> Path:
    """Give a 3-channel image a fully opaque alpha channel.

    Qwen Image 2.1 decodes four channels, and Draw Things feeds an RGB moodboard
    or init image to that VAE with an empty alpha, which makes the reference look
    transparent and washes the result out. Images that already carry alpha are
    left alone.
    """
    try:
        from PIL import Image

        image = Image.open(path)
        if image.mode in ("RGBA", "LA", "PA"):
            return path
        opaque = image.convert("RGBA")
        opaque.putalpha(255)
        target = Path(tempfile.mkdtemp(prefix="dt-mcp-")) / path.name
        opaque.save(target)
        return target
    except Exception:
        return path


def clean_alpha(frame: Any, argb: bool = False) -> Any:
    """Fix the byte order and drop a 4th channel that carries no real cutout.

    Qwen Image 2.1 decodes four channels, and Draw Things hands them back as
    ARGB rather than RGBA. Read as RGBA that turns a red render yellow and a
    blue one red, so the channels are reordered here. Ordinary prompts get a
    solid alpha and drop the channel; a real cutout keeps it, which requires
    both clear and solid pixels.
    """
    channels = int(getattr(frame, "channels", 3) or 3)
    if channels != 4:
        return frame
    data = bytes(frame.data)
    if argb:
        alpha, red, green, blue = data[0::4], data[1::4], data[2::4], data[3::4]
    else:
        alpha, red, green, blue = data[3::4], data[0::4], data[1::4], data[2::4]
    total = len(alpha)
    keep_alpha = (
        total > 0
        and alpha.count(0) / total >= 0.05
        and alpha.count(255) / total >= 0.05
    )
    step = 4 if keep_alpha else 3
    out = bytearray(total * step)
    out[0::step] = red
    out[1::step] = green
    out[2::step] = blue
    if keep_alpha:
        out[3::4] = alpha
    return replace(frame, data=bytes(out), channels=4 if keep_alpha else 3)


def save_images(job: Job, frames: Sequence[Any]) -> tuple[list[str], list[int]]:
    files: list[str] = []
    seeds: list[int] = []
    argb = bool(MODELS[job.model].get("argb_output"))
    for frame in frames:
        metadata = getattr(frame, "metadata", None) or {}
        frame = clean_alpha(frame, argb=argb)
        path = allocate(job.out_dir, job.slug)
        try:
            frame.to_file(str(path))
        except Exception as exc:
            with contextlib.suppress(OSError):
                path.unlink()
            raise GenError(
                f"Generated the image but could not save it: {sanitize(exc)}"
            ) from exc
        if job.repair_edges:
            repair_tile_edges(path)
        files.append(str(path))
        seed = metadata.get("seed") if isinstance(metadata, dict) else None
        if isinstance(seed, int):
            seeds.append(seed)
    return files, seeds


def contact_sheet(frames: Sequence[Any], path: Path) -> None:
    from PIL import Image

    picks = [0, len(frames) // 2, len(frames) - 1]
    thumbs = []
    for index in picks:
        frame = frames[index]
        mode = {1: "L", 3: "RGB", 4: "RGBA"}.get(int(frame.channels), "RGB")
        image = Image.frombytes(
            mode,
            (int(frame.width), int(frame.height)),
            bytes(frame.data)[: int(frame.width) * int(frame.height) * len(mode)],
        ).convert("RGB")
        scale = 240 / max(1, image.height)
        thumbs.append(image.resize((max(1, int(image.width * scale)), 240)))
    gap = 8
    width = sum(thumb.width for thumb in thumbs) + gap * (len(thumbs) - 1)
    sheet = Image.new("RGB", (width, 240), (24, 24, 24))
    offset = 0
    for thumb in thumbs:
        sheet.paste(thumb, (offset, 0))
        offset += thumb.width + gap
    sheet.save(path, format="PNG")


def save_video(
    job: Job, result: Any
) -> tuple[list[str], list[str], list[int], bool, int]:
    try:
        from imageio_ffmpeg import write_frames
    except ImportError as exc:
        raise GenError(
            "Video export needs the ffmpeg extra in the skill environment.",
            fix="Run install.sh, then retry.",
        ) from exc

    frames = list(result)
    if not frames:
        raise GenError("The video render returned no frames.")
    profile = video_profile(job.master)
    fps = int(job.fps or 24)

    path = allocate(job.out_dir, job.slug, profile["suffix"])
    audio = getattr(result, "audio", None)
    seconds = len(frames) / fps
    if audio is not None:
        with contextlib.suppress(Exception):
            if float(getattr(audio, "duration", 0) or 0) > seconds + 0.05:
                audio = audio.slice(0.0, seconds / float(audio.duration))

    audio_file: str | None = None
    if audio is not None:
        handle = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        handle.close()
        audio_file = handle.name
        try:
            audio.to_file(audio_file)
        except Exception as exc:
            raise GenError(f"Could not write the audio track: {sanitize(exc)}") from exc

    first = frames[0]
    try:
        writer = write_frames(
            path=str(path),
            size=(int(first.width), int(first.height)),
            fps=fps,
            codec=profile["codec"],
            pix_fmt_in="rgba" if int(first.channels) == 4 else "rgb24",
            pix_fmt_out=profile["pix_fmt_out"],
            quality=profile["quality"],
            macro_block_size=1,
            output_params=list(profile["output_params"]),
            audio_path=audio_file,
            audio_codec=profile["audio_codec"] if audio_file else None,
        )
        try:
            writer.send(None)
            for frame in frames:
                writer.send(bytes(frame.data))
        finally:
            writer.close()
    except Exception as exc:
        with contextlib.suppress(OSError):
            path.unlink()
        raise GenError(
            f"Could not write the {profile['label']} video: {sanitize(exc)}"
        ) from exc
    finally:
        if audio_file:
            with contextlib.suppress(OSError):
                os.unlink(audio_file)

    previews: list[str] = []
    poster = allocate(job.out_dir, f"{job.slug}_poster")
    try:
        frames[len(frames) // 2].to_file(str(poster))
        previews.append(str(poster))
    except Exception as exc:
        with contextlib.suppress(OSError):
            poster.unlink()
        log(f"Could not write the poster: {sanitize(exc, 160)}")

    sheet = allocate(job.out_dir, f"{job.slug}_sheet")
    try:
        contact_sheet(frames, sheet)
        previews.append(str(sheet))
    except Exception as exc:
        with contextlib.suppress(OSError):
            sheet.unlink()
        log(f"Could not write the contact sheet: {sanitize(exc, 160)}")

    metadata = getattr(first, "metadata", None) or {}
    seed = metadata.get("seed") if isinstance(metadata, dict) else None
    return (
        [str(path)],
        previews,
        ([seed] if isinstance(seed, int) else []),
        audio is not None,
        len(frames),
    )


def job_to_dict(job: Job) -> dict[str, Any]:
    return {
        "version": VERSION,
        "mode": job.mode,
        "media": job.media,
        "model": job.model,
        "prompt": job.prompt,
        "negative": job.negative,
        "seed": job.seed,
        "width": job.width,
        "height": job.height,
        "count": job.count,
        "strength": job.strength,
        "upscale": job.upscale,
        "settings": job.settings,
        "init": str(job.init) if job.init else None,
        "refs": [str(path) for path in job.refs],
        "controls": [[str(path), kind] for path, kind in job.controls],
        "loras": [[name, weight] for name, weight in job.loras],
        "fps": job.fps,
        "frames": job.frames,
        "master": job.master,
        "task": job.task or None,
    }


#: The PNG text chunk that carries the job record, so a render is one file.
RECORD_KEY = "djv.gen.record"


def embed_record(path: Path, record: dict[str, Any]) -> bool:
    """Write the job record into the PNG itself, without re-encoding it.

    An iTXt chunk goes in just before IEND, so the pixels, Draw Things' XMP and
    any colour profile are untouched.
    """
    try:
        import struct
        import zlib

        data = path.read_bytes()
        if not data.startswith(b"\x89PNG\r\n\x1a\n"):
            return False
        if RECORD_KEY.encode("ascii") in data:
            return True
        end = data.rfind(b"IEND")
        if end < 4:
            return False
        text = json.dumps(record, separators=(",", ":")).encode("utf-8")
        body = (
            RECORD_KEY.encode("latin-1")
            + b"\x00"  # keyword terminator
            + b"\x00"  # compression flag: none
            + b"\x00"  # compression method: none
            + b"\x00"  # language tag (empty)
            + b"\x00"  # translated keyword (empty)
            + text
        )
        chunk = (
            struct.pack(">I", len(body))
            + b"iTXt"
            + body
            + struct.pack(">I", zlib.crc32(b"iTXt" + body) & 0xFFFFFFFF)
        )
        path.write_bytes(data[: end - 4] + chunk + data[end - 4 :])
        return True
    except OSError as exc:
        log(f"Could not embed the render record in {path.name}: {sanitize(exc, 160)}")
        return False


def read_record(path: Path) -> dict[str, Any] | None:
    """The record embed_record wrote, if this file has one."""
    try:
        from PIL import Image

        with Image.open(path) as image:
            # PNG text chunks land in image.text; some files also repeat them
            # in image.info, so check both.
            raw = None
            for source in (getattr(image, "text", None), image.info):
                if isinstance(source, dict) and RECORD_KEY in source:
                    raw = source[RECORD_KEY]
                    break
    except Exception:
        return None
    if not raw:
        return None
    try:
        data = json.loads(raw if isinstance(raw, str) else raw.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    return data if isinstance(data, dict) else None


def write_sidecar(job: Job, first_file: str) -> str | None:
    """A video's .json record; images carry theirs inside the PNG."""
    if job.media != "video":
        return None
    path = Path(first_file).with_suffix(".json")
    try:
        path.write_text(json.dumps(job_to_dict(job), indent=1), encoding="utf-8")
    except OSError as exc:
        log(f"Could not write the replay record {path.name}: {sanitize(exc, 160)}")
        return None
    return str(path)


# ---------------------------------------------------------------------------
# Progress, cancellation and output hygiene
# ---------------------------------------------------------------------------

#: Called from the render thread with the latest progress snapshot: ``stage``,
#: ``step``, ``total``, ``percent``, ``message``, and optionally ``preview`` (a
#: PNG path written from the streamed preview image).
ProgressHook = Callable[[dict[str, Any]], None]


class _ThreadStdout:
    """A ``sys.stdout`` stand-in that sends one thread's writes to stderr.

    The Draw Things SDK prints from whichever thread drives it. Swapping the
    global ``sys.stdout`` for the length of a render would also silence the MCP
    transport on the main thread, so this proxy routes only the threads that
    opt in.
    """

    def __init__(self, real: Any) -> None:
        self._real = real
        self._quiet: set[int] = set()

    def quiet(self) -> None:
        self._quiet.add(threading.get_ident())

    def loud(self) -> None:
        self._quiet.discard(threading.get_ident())

    def write(self, text: str) -> int:
        stream = sys.stderr if threading.get_ident() in self._quiet else self._real
        return stream.write(text)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)


_STDOUT: _ThreadStdout | None = None


@contextlib.contextmanager
def quiet_thread():
    """Keep this thread's stray prints off the protocol stream."""
    global _STDOUT
    if _STDOUT is None:
        current = sys.stdout
        if isinstance(current, _ThreadStdout):
            _STDOUT = current
        else:
            _STDOUT = _ThreadStdout(current)
            sys.stdout = _STDOUT
    _STDOUT.quiet()
    try:
        yield
    finally:
        _STDOUT.loud()


class _Progress:
    """Turn Draw Things signposts into a monotonic, pollable snapshot.

    The SDK streams one signpost per stage and per sampling step, and hands the
    callback the decoded preview image. Nothing here blocks the stream: a
    preview is written at most once a second, and everything else is bookkeeping.
    """

    def __init__(self, job: Job, hook: ProgressHook | None) -> None:
        self.job = job
        self.hook = hook
        self.steps = max(1, int(job.settings.get("steps") or 1))
        # A batch shares one sampling loop, so the loop length is `steps`, not
        # steps x count. If the app restarts the counter (a second pass or a
        # per-image loop) the total grows to match.
        self.total = self.steps
        self.finished = 0
        self.last_step = 0
        self.sampled = False
        self.percent = 0
        self.preview_at = 0.0
        self.state: dict[str, Any] = {
            "stage": "starting",
            "step": 0,
            "total": self.total,
            "percent": 0,
            "message": "Starting",
        }

    def seed(self, stage: str, message: str, step: int | None = None) -> None:
        """Report a stage that has no signpost of its own."""
        if self.hook is None:
            return
        if step is not None:
            self.last_step = step
        absolute = self._absolute(self.last_step)
        if self.total:
            self.percent = max(self.percent, round(100 * absolute / self.total))
        self.state = {
            **self.state,
            "stage": stage,
            "step": absolute,
            "percent": self.percent,
            "message": message,
        }
        self.hook(self.state)

    def __call__(self, signpost: Any, preview: Any = None) -> None:
        """The ``RequestBuilder.on_progress`` callback."""
        if self.hook is None:
            return
        if signpost is not None:
            if signpost.is_set("sampling"):
                step = int(signpost.sampling.step)
                if step < self.last_step and self.sampled:
                    # The counter restarted: another pass over the batch.
                    self.finished += self.steps
                    self.total = max(self.total, self.finished + self.steps)
                self.sampled = True
                self.seed("sampling", f"Sampling step {step}/{self.steps}", step=step)
            elif signpost.is_set("second_pass_sampling"):
                step = int(signpost.second_pass_sampling.step)
                self.sampled = True
                self.seed("second pass", f"Second pass step {step}/{self.steps}", step=step)
            elif signpost.is_set("text_encoded"):
                self.seed("prompt", "Encoded the prompt")
            elif signpost.is_set("image_decoded"):
                if self.sampled:
                    self.seed("decoding", "Decoding the image")
            elif signpost.is_set("image_encoded"):
                # Draw Things sends this before the first step as well, so it
                # only means "finishing" once something has actually sampled.
                if self.sampled:
                    self.seed("finishing", "Finishing the image")
            elif signpost.is_set("face_restored"):
                self.seed("face restore", "Restoring faces")
            elif signpost.is_set("image_upscaled"):
                self.seed("upscaling", "Upscaling")
        self._preview(preview)

    def _absolute(self, step: int) -> int:
        return max(0, min(self.finished + max(0, step), self.total))

    def _preview(self, preview: Any) -> None:
        """Write the streamed preview where the client can look at it."""
        if preview is None:
            return
        now = time.monotonic()
        if now - self.preview_at < 1.0:
            return
        path = self.job.out_dir / ".preview.png"
        try:
            self.job.out_dir.mkdir(parents=True, exist_ok=True)
            preview.to_file(str(path))
        except Exception:
            return
        self.preview_at = now
        self.state = {**self.state, "preview": str(path)}


async def _generate(
    job: Job, service: Any, request: Any, cancel: threading.Event | None
) -> Any:
    """Await the gRPC stream, honouring cancellation and the job's deadline.

    ``asyncio.wait_for`` would cancel the stream but could not be interrupted
    from outside the render thread; this polls both a deadline and the shared
    cancel flag, so a cancelled job stops holding the GPU.
    """
    task = asyncio.ensure_future(service.generate(request))
    deadline = time.monotonic() + float(job.timeout or DEFAULT_TIMEOUT)
    try:
        while True:
            done, _ = await asyncio.wait({task}, timeout=0.25)
            if task in done:
                return task.result()
            if cancel is not None and cancel.is_set():
                raise GenError(
                    "The render was cancelled.",
                    fix="Submit it again if you still want the result.",
                )
            if time.monotonic() >= deadline:
                raise GenError(
                    f"The render did not finish within {job.timeout:.0f}s.",
                    fix="Try a smaller --size or fewer --count, then retry.",
                )
    finally:
        if not task.done():
            task.cancel()
            with contextlib.suppress(BaseException):
                await task


async def probe(timeout: float = 4.0) -> dict[str, Any]:
    """Cheap liveness check: connect and count installed models."""
    try:
        from drawthings_py import DrawThings
    except ImportError:
        return {"reachable": False, "error": "The Draw Things SDK is not installed."}
    host, port = connection()
    service = None
    try:
        service = DrawThings.grpc(
            host=host, port=port, progressbar=False, disable_messages=True
        )
        with quiet_thread():
            await asyncio.wait_for(service.connect(), timeout=timeout)
            info = await service.get_models()
        return {
            "reachable": True,
            "host": host,
            "port": port,
            "models": len(installed_files(info)),
            "uncurated": uncurated_models(info),
            "loras": len(installed_lora_files(info)),
            "uncurated_loras": uncurated_loras(info),
        }
    except Exception as exc:
        return {"reachable": False, "host": host, "port": port, "error": sanitize(exc)}
    finally:
        if service is not None:
            with contextlib.suppress(Exception):
                await service.close()


async def render(
    job: Job,
    on_progress: ProgressHook | None = None,
    cancel: threading.Event | None = None,
) -> dict[str, Any]:
    try:
        from drawthings_py import Configs, DrawThings, RequestBuilder
    except ImportError as exc:
        raise GenError(
            "The Draw Things Python SDK is missing from the skill environment.",
            fix="Run install.sh, or delete the venv and run run.sh again.",
        ) from exc

    host, port = connection()
    if host not in {"127.0.0.1", "localhost", "::1", "[::1]"}:
        log(f"Using remote host {host}; its TLS certificate is not hostname-verified.")

    try:
        connect_timeout = float(os.environ.get("DRAWTHINGS_CONNECT_TIMEOUT", "5") or 5)
    except ValueError:
        connect_timeout = 5.0

    started = time.perf_counter()
    progress = _Progress(job, on_progress)
    progress.seed("connecting", f"Connecting to Draw Things at {host}:{port}")
    service = None
    try:
        service = DrawThings.grpc(
            host=host, port=port, progressbar=False, disable_messages=True
        )
        try:
            with quiet_thread():
                await asyncio.wait_for(service.connect(), timeout=connect_timeout)
                info = await service.get_models()
        except Exception as exc:
            raise GenError(
                f"Could not reach Draw Things at {host}:{port}.",
                fix="Open Draw Things and enable Settings > API Server "
                "(gRPC, TLS, port 7859), then retry.",
            ) from exc

        requested = str(job.settings.get("model") or "")
        if not requested:
            raise GenError(f"The preset for {job.model} has no model file.")
        model_file = resolve_installed(
            requested, installed_files(info), MODELS[job.model].get("model_family")
        )
        progress.seed("preparing", f"Loading {Path(model_file).name}")
        refs = job.refs
        init = job.init
        if MODELS[job.model].get("rgba_input"):
            refs = tuple(opaque_rgba(path) for path in refs)
            if init is not None:
                init = opaque_rgba(init)

        config = Configs.from_json(json.dumps(job.settings))
        config["model"] = model_file
        config["width"] = job.width
        config["height"] = job.height
        config["seed"] = job.seed
        config["batch_count"] = 1
        config["batch_size"] = job.count
        config["loras"] = []
        for name, weight in job.loras:
            config.add_lora(resolve_lora(name, info), weight, "All")
        if job.media == "video":
            config["num_frames"] = job.frames
            config["fps"] = job.fps
        elif job.init is not None and job.strength is not None:
            config["strength"] = job.strength

        try:
            request = RequestBuilder(config, job.prompt, job.negative)
            request.on_progress(progress)
            for path in refs:
                request.add_moodboard_image(str(path))
            if init is not None:
                request.init_image(str(init))
            for path, kind in job.controls:
                request.control_image(str(path), kind)
        except Exception as exc:
            raise GenError(
                f"Could not attach the input images: {sanitize(exc)}"
            ) from exc

        log(
            f"{job.mode} · {job.model} · {job.width}x{job.height}"
            + (f" · {job.frames} frames at {job.fps} fps" if job.media == "video" else f" · count {job.count}")
            + f" · seed {job.seed}"
        )
        progress.seed("rendering", "Waiting for the first step")
        try:
            with quiet_thread():
                result = await _generate(job, service, request, cancel)
        except GenError:
            raise
        except Exception as exc:
            raise GenError(
                f"Draw Things could not finish the render: {sanitize(exc)}"
            ) from exc

        progress.seed("saving", "Saving the render", step=progress.total)
        actual_frames = job.frames
        if job.media == "video":
            files, previews, seeds, has_audio, actual_frames = save_video(job, result)
        else:
            frames = list(result)
            if not frames:
                raise GenError("Draw Things returned no images.")
            files, seeds = save_images(job, frames)
            previews, has_audio = [], False

        if job.media == "video":
            record = write_sidecar(job, files[0])
        else:
            record = None
            for path in files:
                embed_record(Path(path), job_to_dict(job))
        payload: dict[str, Any] = {
            "ok": True,
            "mode": job.mode,
            "model": job.model,
            "size": f"{job.width}x{job.height}",
            "seed": job.seed,
            "task": job.task or None,
            "files": files,
            "seeds": seeds,
            "display": previews if job.media == "video" else files,
            "elapsed_s": round(time.perf_counter() - started, 2),
        }
        if job.media == "video":
            payload.update(
                kind="video",
                video_format="prores4444" if job.master else "h264",
                fps=job.fps,
                frames=actual_frames,
                duration_s=round((actual_frames or 0) / (job.fps or 24), 2),
                audio=has_audio,
                preview=previews,
            )
        if job.hint:
            payload["hint"] = job.hint
        if record:
            payload["record"] = record
        if job.source:
            payload["from"] = str(job.source)
        return payload
    finally:
        if service is not None:
            with contextlib.suppress(Exception):
                await service.close()


# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # type: ignore[override]
        raise UsageError(message)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = Parser(
        prog="gen",
        description="Images, edits, and short videos with local Draw Things models.",
    )
    parser.add_argument("prompt", nargs="?", help="prompt text")

    parser.add_argument("--model", help="model key or alias")
    parser.add_argument("--quality", choices=("draft", "standard", "hero"))
    parser.add_argument("--size", help="16:9, 1344x768, 1024, 9:16@draft, 720")
    parser.add_argument("--count", type=int, help="images per request, 1-4")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument(
        "--turbo",
        action="store_true",
        help="use the model's few-step recipe (built-in or LoRA)",
    )
    parser.add_argument("--negative")

    parser.add_argument("--init", help="init image (img2img / first video frame)")
    parser.add_argument(
        "--upscale", help="enlarge --init by this factor (2 or 4)"
    )
    parser.add_argument("--strength", type=float)
    parser.add_argument("--ref", action="append", help="reference image")
    parser.add_argument("--control", action="append", help="FILE:TYPE")
    parser.add_argument("--lora", action="append", help="FILE[:WEIGHT]")

    parser.add_argument("--video", action="store_true", help="render a clip")
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--frames", type=int)
    parser.add_argument("--h264", action="store_true", help="small MP4 instead of the ProRes 4444 master")

    parser.add_argument("--from", dest="replay", metavar="FILE", help="replay a PNG or job record")
    parser.add_argument("--out", help="exact output folder (disables task folders)")
    parser.add_argument("--project-root", help="folder that --out must stay inside")
    parser.add_argument("--task", help="task folder to continue (default: new dated one)")
    parser.add_argument("--allow-outside", action="store_true")
    parser.add_argument("--timeout", type=float)

    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)




