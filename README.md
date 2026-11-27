# Draw Things MCP

*DJV.TOOLS · Gen — the local rendering stage.*

Lets Bionic create images and short videos on your Mac by driving the **Draw
Things** app for you. No cloud, no API keys, nothing leaves the machine.

> **Status: early development.** Part of
> [DJV.TOOLS](https://dannyjevriend.com/tools) — Story → Prep → DoP → **Gen**.
> This is the beginning of `djv.tools.gen`. Design notes:
> [`docs/DJV.TOOLS.architecture.md`](docs/DJV.TOOLS.architecture.md).

## Why this one

Most Draw Things MCP servers are thin bridges to the app's compatibility API:
they generate and transform, but they use whatever model happens to be open, and
they can't switch models, take reference or control images, render video, or
reproduce a result once the session ends. This one drives Draw Things' native
gRPC engine instead, so every request picks its model, carries references,
control images and LoRAs, or renders a clip — and the full recipe travels inside
the PNG it produces, which is why `replay` still works months later, on another
machine, with no database, session registry or asset ID. Around that engine sits
a small, opinionated layer: eleven curated models with plain-language notes,
LoRA recipes that carry their own steps and guidance, three quality tiers and
an exact size table, so the assistant makes sensible choices
instead of guessing at legacy 512px defaults — behind seven focused tools that
validate their input, offer a dry run, and keep writes inside the folder you
named. And it needs nothing else: no headless server, no workflow graphs, no
cloud account, no Node, no keys. It uses the Draw Things app you already have,
speaks to it only over loopback, and installs itself on first run.

## How it fits together

```
You → Bionic → this server (stdio pipe) → Draw Things (local gRPC, :7859) → image
```

Draw Things draws; this package only translates. Bionic starts `run.sh` and talks
to it over a pipe, so there is no port to open and nothing to log in to.

## Security & privacy

Everything stays on loopback: Bionic talks to this server over a pipe, and the
server talks to Draw Things on `127.0.0.1:7859`. There is no authentication and
no traffic leaves the machine — which also means **do not expose port 7859** to
your network. Renders go to `<project>/generated`, and `out` is kept inside
the project unless `allow_outside` is set.

## Setup

1. **Draw Things** → Settings → API Server: on, **gRPC + TLS, port 7859**.
   Check with `lsof -nP -iTCP:7859 -sTCP:LISTEN`. *(Port 7860 is a different,
   older interface — this package doesn't use it.)*
2. **Quit Bionic (⌘Q)**, then from this folder run:

   ```sh
   sh setup.sh
   ```

   It creates the Python environment (~1 minute, once) and adds this server to
   Bionic's config, saving a backup first. Using another MCP client? It prints
   the JSON to paste instead.
3. **Reopen Bionic** and start a new chat.

You need Apple Silicon, Draw Things, and `uv` (or Python 3.11+). No Node, no
Homebrew, no accounts. **There is no `.skill` to install — this folder is the
whole thing.**

## How to use it

| You say | What happens |
| --- | --- |
| "A lighthouse at sunset, wide" | one image, settings chosen for you |
| "Same but at night" | edit of the last image |
| "Give me three options" | three images |
| "Turn this photo into a watercolour" | attach it, it restyles |
| "A 5-second clip of waves" | video |
| "A lighthouse at sunset, turbo" | dev at 4 steps (hero + turbo) |
| "Quick Qwen edit of this" | qwen21 + Lightning, 4 steps |
| "A fast first/last-frame clip" | h3 + PDMD, 4 steps |
| "Do that again, different seed" | replay with one change, same task folder |

The easiest request is just to say **“turbo”**: on its own that means hero
(dev + Turbo, 4 steps). Add a tier or model to turbocharge that choice —
“draft, turbo” is a no-op because Klein is already 4-step. Name a specific
adapter when you want one: `dev-turbo`, `qwen-lightning`, `h3-pdmd`,
`krea2-distill`, or `h3-flf2v`.

## The seven tools

| Tool | Does | Options |
| --- | --- | --- |
| `generate` | text → image | `quality`, `size`, `count`, `seed`, `steps`, `lora`, `turbo`, `task`, `wait` |
| `transform` | image → image | `init`, `strength` (0.7), `ref`, `control`, `lora`, `turbo`, `task`, `wait` |
| `upscale` | image → larger image | `init`, `factor` (2), `size`, `task`, `wait` |
| `video` | text/image → clip | `seconds`/`frames`, `h264`, `init`, `ref`, `lora`, `turbo`, `task`, `wait` |
| `replay` | reproduce a render | `source` (PNG, or a video's `.json`) + overrides, `turbo`, `task`, `wait` |
| `status` | a render's progress, where files go, is it up? | `job`, `probe: true` |
| `guide` | which model is good at what | — |

## Renders are jobs

A render tool holds the call open for 20 seconds (`wait`), so a fast image comes
back finished in the same turn. Anything longer returns a job id instead:

```json
{"ok": true, "state": "running", "job": "5f3c0a",
 "progress": {"stage": "sampling", "step": 12, "total": 40, "percent": 30,
              "message": "Sampling step 12/40"},
 "poll": {"tool": "status", "params": {"job": "5f3c0a"}}}
```

Poll that id with `status`. Add `"wait": 30` and that call holds until the
render settles — no `sleep` in a shell, no wasted turn — or leave it off for an
instant look. The finished payload (the same one the tool would have returned)
appears once the render is done. Don't submit the render again: a second attempt
becomes a second job on the GPU. One render runs at a time, so a new submission
waits in `queued` rather than opening a second stream, and cancelling the call
cancels the render.

While it runs, `progress` carries the stage, step, total, percent and a message,
plus `preview` — the path to `.preview.png` in the task folder, refreshed about
once a second. That is the only reason a long render is now boring instead of
mysterious.

## Models and sizes

Images: `klein4b` (default, fastest) · `klein9b` (more detail) · `dev` (best,
slower) · `ernie` (photographic; the only one that takes negative prompts) ·
`qwen21` (generate *and* edit, up to 10 reference images, native 2K) · `krea2`
(fast, stylised, 8 steps) · `krea2raw` (the undistilled base, for LoRA work) ·
`seedvr` (SeedVR2: one-step 2-4x upscale or restore of an existing image;
`transform` with `init` and `upscale`, no prompt, 7B or 3B — whichever is
installed).
Video: `h3` (with audio) · `h3ref` (up to 9 reference images) · `ltx` (fast).
Quality tiers pick for you: image `draft/standard/hero` → klein4b/klein9b/dev;
video → ltx/h3/h3. New models join by name; the tiers stay put.

LoRAs are chosen by name, not by guessing a file name or a step count:
`dev-turbo` runs `dev` in 4 steps, `qwen-lightning` runs `qwen21` in 4 steps,
`h3-pdmd` runs `h3` video in 4 steps, `krea2-distill` makes `krea2raw` behave
like the 8-step Turbo checkpoint, and `h3-flf2v` adds the first/last-frame
adapter to `h3`. Each recipe is a normal preset in `presets/`, so its steps,
guidance and shift are visible and editable. `guide` lists the names per model;
a bare `FILE[:WEIGHT]` still works, and an explicit `steps` wins over the
recipe. Tiers stay LoRA-free: `quality: "hero"` is still 28-step `dev`, while
`quality: "hero"` plus `lora: ["dev-turbo"]` is the 4-step recipe.

`turbo: true` is a modifier, not a fourth tier: it asks the model you already
chose for its few-step path. `dev` gains `dev-turbo` (28→4 steps), `qwen21`
gains `qwen-lightning` (40→4), `krea2raw` gains `krea2-distill` (52→8), and
`h3`/`h3ref` gain `h3-pdmd` (50→4; trained on FL2VA, tested on Ref2VA).
Klein 4B/9B, Krea 2 Turbo, LTX and SeedVR2 are already few-step checkpoints,
so turbo is a no-op there. That keeps the two decisions separate:
`draft`/`standard`/`hero` choose *how much model*, while `turbo` chooses *how
many steps*. For FLUX.2 that means draft = 4B, standard =
9B, hero = dev, and hero + turbo = dev at 4 steps. A style LoRA can ride along;
a second speed LoRA is refused.

For FLUX.2 stills, that gives four clean choices:

| Want | Request | Model | Steps |
| --- | --- | --- | --- |
| Fastest, most iterations | `quality: "draft"` | Klein 4B | 4 |
| More detail, still fast | `quality: "standard"` | Klein 9B | 4 |
| Best detail, can wait | `quality: "hero"` | dev | 28 |
| Best detail, fast | `quality: "hero"` + `turbo: true` | dev + Turbo LoRA | 4 |

`size` takes a ratio (`16:9`), exact pixels (`1344x768`), a square (`1024`), or
nothing. An upscale takes `factor` instead: the target is the source times the
factor, snapped to Draw Things' 64-pixel blocks. There is no working size cap;
the engine takes 64-px blocks, so an 8K or 16K target is a matter of time and
memory. Renders over 4 MP tile automatically to fit in memory; tiled renders
leave a dark hairline on the last row and column, which the save pass repairs.

## Where your files go

Each idea gets a task folder inside the active Bionic project:

```
<project>/generated/2026_11_18_lighthouse_at_sunset/
  lighthouse_at_sunset_0001.png
  lighthouse_at_sunset_0002.png   ← reroll, same prompt
  lighthouse_at_night_0001.png    ← variation using the first image as init
  waves_0001.mp4             ← video for the same idea
  waves_0001_poster_0001.png
```

Rerolls of the same prompt, variations that reuse a render as `init`/`ref`, and
replays all stay in the same task folder. A new prompt with no inputs starts a
new dated one. Every result returns `task`; pass it back to continue that folder
even on a later day. `status` lists the 10 most recent tasks.

Video masters, posters, contact sheets and their `.json` records live together
in the task folder. Images need no sidecar: the job record is embedded in the
PNG, inputs included, so a render is a single file. The server asks Bionic for
the project folder on every call (and uses Bionic's most recently active
project if the client does not answer), so switching projects switches the
destination. If the project has no working directory or is not writable, the
render falls back to `~/Pictures/drawthings` and the result includes a `note`
saying where it went. An explicit `out` — or
`DRAWTHINGS_OUTPUT_DIR` — means exactly that folder and turns task grouping off.

Every PNG embeds its recipe, so replay works later. Video is a ProRes `.mov` by
default; add `h264` for a small `.mp4`. Add the folder to your `.gitignore` if
the project is a repository — this one already ignores `generated/`.

## If something breaks

| Symptom | Fix |
| --- | --- |
| "Could not reach Draw Things" | App open? API Server on with gRPC + TLS on **7859**? |
| "The model … is not installed" | Download it in Draw Things, or ask for another model. |
| Renders ended up in `~/Pictures/drawthings` | The project folder was missing or not writable; the result's `note` says why. |
| No tools in Bionic | Check the `ng-mcp.json` entry, then fully quit and relaunch. |
| First request is slow | The `dev` model loads once; later requests are fast. |
| A render returned `state: running` | Poll `status` with the `job` id — do not submit it again. |
| `status` times out too | It shouldn't: nothing blocks the event loop. Restart the server and check the log on stderr. |

## Inside

`server.py` is the seven tools. `gen.py` is the engine: models, sizes, validation,
rendering. It uses Draw Things' native gRPC API rather than the older HTTP one,
which is why model switching, references, control images, video and replay
work at all.

`server.py` · `gen.py` · `presets/` · `run.sh` · `install.sh` · `setup.sh` ·
`audit.sh` · `docs/` · `upstream/`

## Credits

Built by **[Danny Hollander](https://dannyjevriend.com/tools)**.
[Draw Things](https://drawthings.ai/) · [drawthings-py](https://github.com/kcjerrell/drawthings-py)
(GPL-3.0, used as a separate package) · [LM Studio / Bionic](https://lmstudio.ai/) ·
presets from [community-models](https://github.com/drawthingsai/community-models).
MIT — see [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
