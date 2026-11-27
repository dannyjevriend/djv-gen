#!/usr/bin/env python3
"""DJV.TOOLS · Gen — Draw Things.

A thin, in-process wrapper over gen.py: every tool builds the argument list
`gen.parse_args` expects and queues gen's own pipeline (build_job -> render), so
the sizing, model and validation rules live in one place. Results are gen's JSON
payloads: `ok`, `display` (the files to attach), `files`, `seed`, `mode`, etc.
Errors come back as `ok:false` with `error` and `fix`.

A render is a job, not a blocking call. Each render tool waits a short while
(`wait`, 20 s by default) so a quick image still answers in one turn; a longer
one returns `{"state": "running", "job": "<id>"}` while the render keeps going
on a worker thread. Poll it with `status` and `job` — never by submitting it
again. Nothing blocks the event loop, so `status`, `guide` and dry runs answer
immediately while the GPU is busy, and a client-side timeout no longer leaves
the server mute.

Renders default to `<project>/generated`, taken from the MCP roots the client
reports (or Bionic's most recently active project when roots are unavailable).
If there is no writable project folder, they fall back to
`~/Pictures/drawthings` and the result carries a `note` saying so.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import secrets
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote, urlparse

import gen  # noqa: E402  (the engine, beside this file)

from mcp.server.fastmcp import Context, FastMCP  # noqa: E402

mcp = FastMCP("djv-gen")

REPEAT = {"ref", "control", "lora"}

#: How long a render tool holds the call open, and the most it will ever hold
#: it. The MCP client gives up after about a minute, so stay well inside that.
INLINE_WAIT = 20.0
MAX_WAIT = 45.0


def _flags(**kw) -> list[str]:
    out: list[str] = []
    for key, val in kw.items():
        if val is None or val is False or val == []:
            continue
        flag = "--" + key.replace("_", "-")
        if key in REPEAT:
            for item in val:
                out += [flag, str(item)]
        elif val is True:
            out.append(flag)
        else:
            out += [flag, str(val)]
    return out


def _wait_seconds(value: float | None) -> float:
    if value is None:
        return INLINE_WAIT
    return max(0.0, min(float(value), MAX_WAIT))


def _img(value: str | None, name: str) -> str | None:
    """Accept a path or a base64 / data-URL image; return a usable path."""
    if not value:
        return None
    if Path(value).expanduser().exists():
        return value
    data = value.split(",", 1)[-1] if value.startswith("data:") else value
    try:
        raw = base64.b64decode(data, validate=True)
    except Exception:
        return value  # let gen raise a clear "cannot read" error
    path = Path(tempfile.mkdtemp(prefix="dt-mcp-")) / f"{name}.png"
    path.write_bytes(raw)
    return str(path)


# --------------------------------------------------------------------------- jobs

#: One render, from the moment it is queued until its files are on disk. The
#: render runs in its own thread; every field below is only touched from the
#: event loop, so the thread reports progress through `call_soon_threadsafe`.
@dataclass
class JobHandle:
    id: str
    label: str
    note: str | None
    state: str = "queued"  # queued | running | done | failed | cancelled
    created: float = field(default_factory=time.time)
    updated: float = field(default_factory=time.time)
    progress: dict = field(default_factory=dict)
    payload: dict | None = None
    error: dict | None = None
    cancel: threading.Event = field(default_factory=threading.Event)
    done: asyncio.Event = field(default_factory=asyncio.Event)
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task | None = None


JOBS: dict[str, JobHandle] = {}
JOB_KEEP = 40
JOB_TTL = 6 * 3600

#: Draw Things renders one thing at a time; queue rather than pile up streams.
#: Built per loop so a test harness calling asyncio.run() twice still works.
_LOCK: asyncio.Semaphore | None = None
_LOCK_LOOP: asyncio.AbstractEventLoop | None = None


def _render_lock() -> asyncio.Semaphore:
    global _LOCK, _LOCK_LOOP
    loop = asyncio.get_running_loop()
    if _LOCK is None or _LOCK_LOOP is not loop:
        _LOCK = asyncio.Semaphore(1)
        _LOCK_LOOP = loop
    return _LOCK


def _prune_jobs() -> None:
    now = time.time()
    for job_id, handle in list(JOBS.items()):
        settled = handle.state in ("done", "failed", "cancelled")
        if settled and now - handle.updated > JOB_TTL:
            JOBS.pop(job_id, None)
    if len(JOBS) <= JOB_KEEP:
        return
    for handle in sorted(JOBS.values(), key=lambda h: h.created):
        if len(JOBS) <= JOB_KEEP:
            break
        if handle.state in ("done", "failed", "cancelled"):
            JOBS.pop(handle.id, None)


def _new_job(label: str, note: str | None) -> JobHandle:
    _prune_jobs()
    while True:
        job_id = secrets.token_hex(3)
        if job_id not in JOBS:
            break
    handle = JobHandle(id=job_id, label=label, note=note)
    JOBS[job_id] = handle
    return handle


def _recent_jobs(limit: int = 6) -> list[dict]:
    handles = sorted(JOBS.values(), key=lambda h: h.created, reverse=True)[:limit]
    return [
        {
            "job": handle.id,
            "state": handle.state,
            "label": handle.label,
            "percent": (handle.progress or {}).get("percent"),
            "age_s": round(time.time() - handle.created),
        }
        for handle in handles
    ]


def _with_note(result: dict, note: str | None) -> dict:
    return {**result, "note": note} if note else result


def _envelope(handle: JobHandle) -> dict:
    """The one shape every render tool and `status(job=...)` return."""
    if handle.state == "done" and handle.payload is not None:
        out = dict(handle.payload)
        out.update(state="done", job=handle.id, label=handle.label)
        return _with_note(out, handle.note)
    if handle.state in ("failed", "cancelled"):
        out = dict(handle.error or {"ok": False, "error": "The render failed."})
        out.update(state=handle.state, job=handle.id, label=handle.label)
        return _with_note(out, handle.note)

    progress = handle.progress or {
        "stage": "queued" if handle.state == "queued" else "starting",
        "percent": 0,
        "message": (
            "Waiting for the render in progress"
            if handle.state == "queued"
            else "Starting"
        ),
    }
    return _with_note(
        {
            "ok": True,
            "state": handle.state,
            "job": handle.id,
            "label": handle.label,
            "elapsed_s": round(time.time() - handle.created, 1),
            "progress": progress,
            "poll": {"tool": "status", "params": {"job": handle.id}},
        },
        handle.note,
    )


def _apply_progress(handle: JobHandle, info: dict) -> None:
    handle.progress = info
    handle.updated = time.time()
    handle.changed.set()


async def _run_job(handle: JobHandle, job: gen.Job) -> None:
    """Run gen.render off the event loop and settle the handle when it ends."""
    try:
        async with _render_lock():
            if handle.cancel.is_set():
                raise asyncio.CancelledError
            handle.state = "running"
            handle.updated = time.time()
            loop = asyncio.get_running_loop()

            def report(info: dict) -> None:
                loop.call_soon_threadsafe(_apply_progress, handle, info)

            def work() -> dict:
                # ffmpeg discovery can hit the network, so it stays off the loop.
                if job.media == "video":
                    gen.require_ffmpeg()
                return asyncio.run(
                    gen.render(job, on_progress=report, cancel=handle.cancel)
                )

            future = asyncio.ensure_future(asyncio.to_thread(work))
            try:
                handle.payload = await asyncio.shield(future)
            except asyncio.CancelledError:
                handle.cancel.set()
                with contextlib.suppress(BaseException):
                    await asyncio.wait_for(future, 10)
                raise
            handle.state = "done"
    except asyncio.CancelledError:
        handle.state = "cancelled"
        handle.error = {
            "ok": False,
            "error": "The render was cancelled.",
            "fix": "Submit it again if you still want the result.",
        }
    except gen.GenError as exc:
        if handle.cancel.is_set():
            handle.state = "cancelled"
            handle.error = {
                "ok": False,
                "error": "The render was cancelled.",
                "fix": "Submit it again if you still want the result.",
            }
        else:
            handle.error = gen.fail(exc)
            handle.state = "failed"
    except Exception as exc:  # never raise into the transport
        handle.error = {"ok": False, "error": gen.sanitize(exc)}
        handle.state = "failed"
    finally:
        handle.updated = time.time()
        handle.done.set()
        handle.changed.set()


def _submit(
    build, flags: list[str], prompt: str, label: str, note: str | None
) -> tuple[JobHandle | None, dict | None]:
    """Build the job inline so bad input fails fast, then queue the render."""
    try:
        args = gen.parse_args(flags)
        if prompt:
            args.prompt = prompt
        job = build(args)
        if args.dry_run:
            return None, _with_note(gen.job_report(job), note)
    except gen.GenError as exc:
        return None, _with_note(gen.fail(exc), note)
    except Exception as exc:  # never raise into the transport
        return None, _with_note({"ok": False, "error": gen.sanitize(exc)}, note)

    handle = _new_job(label, note)
    handle.task = asyncio.create_task(_run_job(handle, job))
    return handle, None


async def _wait(handle: JobHandle, ctx: Context | None, seconds: float) -> dict:
    """Hold the call open for a while, reporting progress; then hand back a job."""
    deadline = time.monotonic() + max(0.0, seconds)
    reported: dict | None = None
    while not handle.done.is_set():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            await asyncio.wait_for(handle.changed.wait(), min(remaining, 2.0))
        except TimeoutError:
            pass
        except asyncio.CancelledError:
            handle.cancel.set()
            raise
        handle.changed.clear()
        info = handle.progress
        if ctx is not None and info and info is not reported:
            reported = info
            with contextlib.suppress(Exception):
                await ctx.report_progress(
                    float(info.get("step") or 0),
                    float(info.get("total") or 0) or None,
                    str(info.get("message") or ""),
                )
    return _envelope(handle)


async def _peek(handle: JobHandle, seconds: float) -> None:
    """Hold a status poll until the render settles or the time is up.

    A poll needs somewhere to wait. Without this the only clock a caller has is
    a shell `sleep`, which costs a tool call and tells nobody anything.
    """
    if seconds <= 0 or handle.done.is_set():
        return
    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(handle.done.wait(), seconds)


# ------------------------------------------------------------------ output folders

#: Bionic's own project bookkeeping, used only when the client does not answer
#: MCP roots. Both files are implementation details; failure falls through to
#: ~/Pictures/drawthings.
BIONIC_HOME = Path.home() / ".lmstudio"
BIONIC_WINDOWS = BIONIC_HOME / ".internal" / "ui-state" / "bionic"
BIONIC_PROJECTS = BIONIC_HOME / "apps" / "bionic" / ".internal" / "projects-registry.json"


def _bionic_active_project() -> tuple[Path | None, str | None]:
    """Best-effort read of the project Bionic has open in its newest window."""
    try:
        windows = sorted(
            BIONIC_WINDOWS.glob("window-*.json"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        if not windows:
            return None, "Bionic has no window state to read."
        state = json.loads(windows[0].read_text(encoding="utf-8"))
        context = state.get("windowContext") or {}
        project = (
            context.get("activeProjectIdentifier")
            or state.get("projectIdentifier")
        )
        if not project:
            return None, "Bionic reports no active project."
        registry = json.loads(BIONIC_PROJECTS.read_text(encoding="utf-8"))
        for identifier, info in (registry.get("json") or {}).get("projects") or []:
            if identifier != project:
                continue
            folder = info.get("projectWorkingDirectoryPath") or ""
            path = Path(folder).expanduser()
            if path.is_dir():
                return path.resolve(), None
            return None, "The active project folder is missing."
    except Exception:
        return None, "Bionic's project state could not be read."
    return None, "Bionic's active project is unknown."


def _root_from_uri(value: str) -> Path | None:
    text = value.strip()
    parsed = urlparse(text)
    if parsed.scheme and parsed.scheme != "file":
        return None
    raw = unquote(parsed.path if parsed.scheme else text)
    path = Path(raw).expanduser()
    if not path.is_dir() or path.resolve() == Path("/"):
        return None
    return path.resolve()


async def _project_root(ctx: Context | None) -> tuple[Path | None, str | None]:
    """First writable filesystem root the client reports, plus a reason if none."""
    note = "No project folder was available." if ctx is None else None
    result = None
    if ctx is not None:
        try:
            # A client that never answers roots/list must not hang the call.
            result = await asyncio.wait_for(ctx.session.list_roots(), timeout=3)
        except Exception:
            note = "This client did not report a project folder."
    for root in getattr(result, "roots", None) or []:
        path = _root_from_uri(str(getattr(root, "uri", "")))
        if path is None:
            continue
        if not os.access(path, os.W_OK):
            note = f"The project folder {path} is not writable."
            continue
        return path, None
    fallback, fallback_note = _bionic_active_project()
    if fallback is not None and os.access(fallback, os.W_OK):
        gen.log(f"MCP roots unavailable; using Bionic's active project {fallback}")
        return fallback, None
    return None, note or fallback_note or "This client reported no filesystem project folder."


async def _output(
    ctx: Context | None, out: str | None, allow_outside: bool
) -> tuple[dict, str | None]:
    """Resolve the folder flags for gen and any note to add to the result."""
    root, note = await _project_root(ctx)
    override = os.environ.get("DRAWTHINGS_OUTPUT_DIR", "").strip()
    if out:
        target = Path(out).expanduser()
        base = root or gen.DEFAULT_OUTPUT_DIR
        if not target.is_absolute():
            target = base / target
        target = target.resolve()
        if root is None:
            note = f"{note} Saved to {target}." if note else f"Saved to {target}."
        return (
            {
                "out": str(target),
                "project_root": str(root or target.parent),
                "allow_outside": allow_outside,
            },
            note,
        )
    if override:
        target = Path(override).expanduser().resolve()
        return (
            {
                "out": str(target),
                "project_root": str(root or target.parent),
                "allow_outside": True,
            },
            f"DRAWTHINGS_OUTPUT_DIR is set; saved to {target}.",
        )
    if root is not None:
        return {"project_root": str(root)}, None
    target = gen.DEFAULT_OUTPUT_DIR.expanduser().resolve()
    reason = f"{note} " if note else ""
    return (
        {
            "out": str(target),
            "project_root": str(target.parent),
            "allow_outside": True,
        },
        f"{reason}Saved to {target} instead.",
    )


def _recent_tasks(folder: Path, limit: int = 10) -> list[str]:
    try:
        tasks = [
            path
            for path in folder.iterdir()
            if path.is_dir() and not path.name.startswith(".")
        ]
        tasks.sort(key=lambda path: path.stat().st_mtime, reverse=True)
        return [path.name for path in tasks[:limit]]
    except OSError:
        return []


async def _output_report(ctx: Context | None) -> dict:
    root, note = await _project_root(ctx)
    override = os.environ.get("DRAWTHINGS_OUTPUT_DIR", "").strip()
    if override:
        folder = Path(override).expanduser()
        source, parent = "DRAWTHINGS_OUTPUT_DIR", (root or None)
    elif root is not None:
        folder, source, parent = root / "generated", "project", root
    else:
        folder, source, parent = gen.DEFAULT_OUTPUT_DIR.expanduser(), "fallback", None
    return {
        "folder": str(folder),
        "source": source,
        "root": str(parent) if parent else None,
        "note": note if source != "project" else None,
        "tasks": _recent_tasks(folder),
    }


# --------------------------------------------------------------------------- tools


def _model_block(media: str) -> str:
    """One line per model of this media, rendered from the gen.MODELS registry."""
    lines = []
    for key, entry in gen.MODELS.items():
        if entry["media"] != media:
            continue
        loras = []
        for lora_key, lora in gen.LORAS.items():
            if key not in lora["models"]:
                continue
            tags = []
            if lora.get("preset"):
                tags.append(
                    f"{gen.load_preset_file(str(lora['preset'])).get('steps')}-step"
                )
            if lora.get("turbo"):
                tags.append("turbo")
            loras.append(
                f"{lora_key} ({', '.join(tags)})" if tags else lora_key
            )
        extra = f" LoRA: {', '.join(loras)}." if loras else ""
        if not loras and entry.get("turbo") == "built-in":
            extra = " Turbo: built-in."
        lines.append(
            f"    {key}: {entry['use_when']} (weak: {entry['avoid']}). "
            f"Prompt: {entry['prompt_gist']}.{extra}"
        )
    return "\n".join(lines)


def _tool(fn):
    """`mcp.tool()`, expanding the model tables in the docstring first.

    The registry in gen.MODELS is the only place model knowledge lives; the
    docstrings carry a distilled version so a caller can pick and prompt a
    model without spending a call on `guide`.
    """
    doc = (fn.__doc__ or "").strip()
    fn.__doc__ = doc.replace("{IMAGE_MODELS}", _model_block("image")).replace(
        "{VIDEO_MODELS}", _model_block("video")
    )
    return mcp.tool()(fn)


@_tool
async def generate(
    ctx: Context,
    prompt: str,
    quality: str | None = None,
    model: str | None = None,
    size: str | None = None,
    count: int | None = None,
    seed: int | None = None,
    steps: int | None = None,
    negative: str | None = None,
    lora: list[str] | None = None,
    turbo: bool = False,
    task: str | None = None,
    out: str | None = None,
    allow_outside: bool = False,
    timeout: float | None = None,
    wait: float | None = None,
    dry_run: bool = False,
) -> dict:
    """Text-to-image. Don't ask the user for options — pick sensible ones.
    To enlarge an existing image, use the `upscale` tool, not this one.
    quality: draft|standard|hero (never combine with model). size: 16:9, 4:3,
    3:2, 1:1, 2:3, 3:4, 9:16, "1344x768", or "1024". count: 1-4.
    lora: one of the names listed under a model below (e.g. dev-turbo), or
    FILE[:WEIGHT]; curated names carry their own steps/guidance.
    turbo: take the model's few-step path — dev/qwen21/h3 add their LoRA,
    while Klein/Krea-Turbo/LTX are already few-step and stay put. Set it when
    the user says "turbo", "fast" or "4-step"; on its own it picks hero.
    Models (`model` or `quality`, never both):
{IMAGE_MODELS}
    `dev` and `qwen21` take minutes on first use, so they normally come back
    as a job. Attach every file in `display`.

    Renders land in `<project>/generated/<task>/`; `task` continues an existing
    task folder (results return its name), omit it for a new idea. A `note`
    explains any fallback.

    Returns the finished render, or `{"state": "running", "job": "<id>"}` when
    it is still going. With a job id, call `status` with `{"job": "<id>"}` and
    `"wait": 30` — that call holds until the render settles, so nothing has to
    sleep in a shell — and never submit the same render again. `wait` here is
    how long this call stays open (default 20 s, max 45).
    """
    output, note = await _output(ctx, out, allow_outside)
    handle, immediate = _submit(
        gen.build_job,
        _flags(quality=quality, model=model, size=size, count=count,
               seed=seed, steps=steps, negative=negative, lora=lora,
               turbo=turbo, task=task, timeout=timeout, dry_run=dry_run,
               **output),
        prompt,
        gen.sanitize(prompt, 60),
        note,
    )
    if immediate is not None:
        return immediate
    return await _wait(handle, ctx, _wait_seconds(wait))


@_tool
async def transform(
    ctx: Context,
    prompt: str | None = None,
    init: str | None = None,
    strength: float | None = None,
    upscale: float | None = None,
    ref: list[str] | None = None,
    control: list[str] | None = None,
    quality: str | None = None,
    model: str | None = None,
    size: str | None = None,
    count: int | None = None,
    seed: int | None = None,
    steps: int | None = None,
    lora: list[str] | None = None,
    turbo: bool = False,
    task: str | None = None,
    out: str | None = None,
    allow_outside: bool = False,
    timeout: float | None = None,
    wait: float | None = None,
    dry_run: bool = False,
) -> dict:
    """Edit, restyle or upscale an image. `init` is the source (path or
    base64/data-URL); strength defaults to 0.7 (0.9-1.0 repaints with the Klein
    models). `ref` adds reference images; `control` takes "FILE:TYPE" (e.g.
    pose.png:pose). With `init`, the source is <Picture 1>; without it, the
    first ref is. Qwen 2.1
    always edits from references: it turns `init` into <Picture 1> and ignores
    `strength`. Inputs inside a task folder join that task; pass `task` to force
    one. lora: a curated name from a model's list below (qwen-lightning,
    dev-turbo) or FILE[:WEIGHT]. turbo: the model's few-step recipe, e.g.
    qwen21 + turbo for a quick 4-step edit; use it for "turbo"/"fast" asks.
    On its own it picks hero.
    To enlarge an image, call the `upscale` tool instead of this one. The
    `upscale` and `model: "seedvr"` parameters below do work here (2x-4x in one
    SeedVR2 restoration pass, no prompt), but `upscale` is the default that
    cannot be mistaken for a restyle.
    Models (`model` or `quality`, never both):
{IMAGE_MODELS}
    Renders land in `<project>/generated/<task>/`.

    Returns the finished render, or `{"state": "running", "job": "<id>"}` when
    it is still going. With a job id, call `status` with `{"job": "<id>"}` and
    `"wait": 30` — that call holds until the render settles, so nothing has to
    sleep in a shell — and never submit the same render again. `wait` here is
    how long this call stays open (default 20 s, max 45).
    """
    output, note = await _output(ctx, out, allow_outside)
    handle, immediate = _submit(
        gen.build_job,
        _flags(init=_img(init, "init"), strength=strength, upscale=upscale,
               ref=[_img(r, f"ref{i}") for i, r in enumerate(ref or [])],
               control=control, quality=quality, model=model, size=size,
               count=count, seed=seed, steps=steps, lora=lora, turbo=turbo,
               task=task, timeout=timeout, dry_run=dry_run, **output),
        prompt or "",
        gen.sanitize(prompt or "upscale", 60),
        note,
    )
    if immediate is not None:
        return immediate
    return await _wait(handle, ctx, _wait_seconds(wait))


@_tool
async def upscale(
    ctx: Context,
    init: str,
    factor: float | None = None,
    size: str | None = None,
    model: str | None = None,
    seed: int | None = None,
    task: str | None = None,
    out: str | None = None,
    allow_outside: bool = False,
    timeout: float | None = None,
    wait: float | None = None,
    dry_run: bool = False,
) -> dict:
    """Enlarge an existing image. Use this for "upscale", "2x", "4x",
    "enlarge", "higher resolution" or "restore detail" - it is the default, so
    do not restyle the picture with generate/transform instead.
    SeedVR2 does it in one restoration pass: no prompt, no strength. `factor`
    (default 2, up to 4) derives the output size from the source in Draw
    Things' 64px blocks; pass `size` ("2048" or "2048x1360") to choose the
    frame instead - do not pass both. `model` is only for naming SeedVR2
    ("seedvr2", "restore", "upscaler"); any other model belongs in
    `transform`, which needs a prompt. There is no working size cap (a 16384 px
    sanity guard only); over 4 MP it tiles to stay inside memory (the tile-edge
    line is repaired after saving), and past 8192 px expect minutes rather than
    seconds.

    Returns the finished render, or `{"state": "running", "job": "<id>"}` when
    it is still going. With a job id, call `status` with `{"job": "<id>"}` and
    `"wait": 30` - that call holds until the render settles, and never submit
    the same render again. `wait` here is how long this call stays open
    (default 20 s, max 45).
    """
    if model:
        key = gen.ALIASES.get(model.strip().lower().replace("_", "-"))
        if key != "seedvr":
            return {
                "ok": False,
                "error": f"`upscale` only runs SeedVR2, not {gen.sanitize(model, 40)}.",
                "fix": "Call transform with init, size and a prompt to restyle "
                "at a larger size instead.",
            }
    if size and factor is not None:
        return {
            "ok": False,
            "error": "Use factor or size, not both.",
            "fix": "factor 2 (the default) derives the target from the source; "
            "give size only to pick the frame yourself.",
        }
    output, note = await _output(ctx, out, allow_outside)
    handle, immediate = _submit(
        gen.build_job,
        _flags(init=_img(init, "init"),
               upscale=None if size else (factor if factor else 2.0),
               size=size, model=model or "seedvr", seed=seed, task=task,
               timeout=timeout, dry_run=dry_run, **output),
        "",
        gen.sanitize(f"upscale {Path(init).name}", 60),
        note,
    )
    if immediate is not None:
        return immediate
    return await _wait(handle, ctx, _wait_seconds(wait))


@_tool
async def video(
    ctx: Context,
    prompt: str,
    init: str | None = None,
    ref: list[str] | None = None,
    quality: str | None = None,
    model: str | None = None,
    size: str | None = None,
    seconds: float | None = None,
    frames: int | None = None,
    h264: bool = False,
    seed: int | None = None,
    steps: int | None = None,
    lora: list[str] | None = None,
    turbo: bool = False,
    task: str | None = None,
    out: str | None = None,
    allow_outside: bool = False,
    timeout: float | None = None,
    wait: float | None = None,
    dry_run: bool = False,
) -> dict:
    """Render a short clip (h3 family). Mode follows inputs: t2v, i2v (init),
    flf2v (init + one ref), ref2v (model h3ref + refs). Default is a ProRes 4444
    .mov; h264=true gives a small .mp4. Use seconds or frames, not both. Needs
    ffmpeg. `display` holds the poster + contact sheet to attach — never the .mov.
    lora: h3-pdmd (4 steps) for speed, or h3-flf2v for first+last frames; a
    bare FILE[:WEIGHT] still works. turbo: h3 and h3ref run the 4-step PDMD
    recipe; ltx is already few-step and stays put. Use it for "fast"/
    "turbo" clips; on its own it stays on h3.
    Models (`model` or `quality`, never both):
{VIDEO_MODELS}
    Clip, poster and contact sheet all land in the same `<project>/generated/<task>/`.
    Clips always outlast the call, so expect a job id.

    Returns the finished render, or `{"state": "running", "job": "<id>"}` when
    it is still going. With a job id, call `status` with `{"job": "<id>"}` and
    `"wait": 30` — that call holds until the render settles, so nothing has to
    sleep in a shell — and never submit the same render again. `wait` here is
    how long this call stays open (default 20 s, max 45).
    """
    output, note = await _output(ctx, out, allow_outside)
    handle, immediate = _submit(
        gen.build_job,
        _flags(video=True, init=_img(init, "init"),
               ref=[_img(r, f"ref{i}") for i, r in enumerate(ref or [])],
               quality=quality, model=model, size=size, seconds=seconds,
               frames=frames, h264=h264, seed=seed, steps=steps, lora=lora,
               turbo=turbo, task=task, timeout=timeout, dry_run=dry_run,
               **output),
        prompt,
        gen.sanitize(prompt, 60),
        note,
    )
    if immediate is not None:
        return immediate
    return await _wait(handle, ctx, _wait_seconds(wait))


@mcp.tool()
async def replay(
    ctx: Context,
    source: str,
    quality: str | None = None,
    model: str | None = None,
    size: str | None = None,
    seed: int | None = None,
    count: int | None = None,
    seconds: float | None = None,
    h264: bool = False,
    turbo: bool = False,
    task: str | None = None,
    out: str | None = None,
    allow_outside: bool = False,
    timeout: float | None = None,
    wait: float | None = None,
    dry_run: bool = False,
) -> dict:
    """Reproduce a previous render from a PNG — the job record is embedded in
    it, inputs included — or from a video's `.json`. Flags passed here override
    the record; the model comes from the source unless `model` overrides it (see
    generate/video or `guide`). The new render joins the source's task folder
    under `<project>/generated/`, or `task` if given. turbo=true re-renders the
    same model with its few-step recipe.

    Returns the finished render, or `{"state": "running", "job": "<id>"}` when
    it is still going. With a job id, call `status` with `{"job": "<id>"}` and
    `"wait": 30` — that call holds until the render settles, so nothing has to
    sleep in a shell — and never submit the same render again. `wait` here is
    how long this call stays open (default 20 s, max 45).
    """
    output, note = await _output(ctx, out, allow_outside)
    handle, immediate = _submit(
        lambda a: gen.build_replay_job(a, gen.read_prompt(a)),
        _flags(**{"from": source}, quality=quality, model=model, size=size,
               seed=seed, count=count, seconds=seconds, h264=h264, turbo=turbo,
               task=task, timeout=timeout, dry_run=dry_run, **output),
        "",
        f"replay {Path(source).name}",
        note,
    )
    if immediate is not None:
        return immediate
    return await _wait(handle, ctx, _wait_seconds(wait))


@mcp.tool()
async def status(
    ctx: Context,
    probe: bool = False,
    job: str | None = None,
    wait: float | None = None,
) -> dict:
    """Where renders go, what the server is doing, and how a render is getting on.

    Pass `job` (the id a render tool returned) to check on one render — do that
    instead of submitting it again. `state` is queued, running, done, failed or
    cancelled; while it runs, `progress` holds stage, step, total, percent, a
    message, and `preview` — a PNG of the frame so far, when the model streams
    one. A finished job returns the same payload the tool would have returned.

    `wait` (seconds, max 45) holds this call until the render settles: use it
    to space polls instead of sleeping in a shell. Omit it for an instant look.

    Without `job`: version, models, sizes, where renders will go, the 10 most
    recent task folders and the recent jobs. probe=true also checks whether the
    Draw Things API server answers (needs gRPC+TLS on port 7859) and lists
    installed model files that no curated preset covers.
    """
    if job:
        handle = JOBS.get(job.strip().lower())
        if handle is None:
            return {
                "ok": False,
                "error": f"No job {gen.sanitize(job, 20)} on this server.",
                "fix": "Call status without a job to list the recent ones.",
                "jobs": _recent_jobs(),
            }
        if wait:
            await _peek(handle, _wait_seconds(wait))
        return _envelope(handle)

    out = {
        "version": gen.VERSION,
        "quality": gen.QUALITY,
        "output": await _output_report(ctx),
        "models": gen.models_report(),
        "sizes": gen.sizes_report(),
        "jobs": _recent_jobs(),
    }
    if probe:
        out["server"] = await asyncio.to_thread(lambda: asyncio.run(gen.probe()))
    return out


@mcp.tool()
def guide() -> dict:
    """Model cheat-sheet straight from gen.MODELS: each model's purpose
    (`note`), when to reach for it (`use_when`/`avoid`), how to prompt it
    (`prompt_gist`/`prompt_style`), media, aliases, limits (`refs_max`,
    `init`, `control`, `negative`, `prompt_optional`, `upscale_only`) and its
    compatible LoRAs; plus `loras` with each LoRA's file, weight range and
    recipe settings, the quality->model tiers and which tool does which job.
    Read-only.
    """
    return {
        **gen.models_report(),
        "quality": gen.QUALITY,
        "tools": {
            "new image": "generate",
            "restyle or edit": "transform",
            "enlarge or restore": "upscale",
            "clip": "video",
            "rerun a render": "replay",
        },
    }


if __name__ == "__main__":
    mcp.run()
