# Prompt styles per model — official vendor guidance

Gathered 2026-11-18 from vendor-published model cards, prompting guides and
prompt-rewriter system prompts only. This is the source material behind the
`use_when` / `avoid` / `prompt_gist` / `prompt_style` fields in `gen.MODELS`;
the registry is the runtime copy, this document is the evidence and the longer
reasoning.

## Why this matters here

Every one of these vendors ships a prompt rewriter or a prompt-writing recipe
(Qwen-Image 2.1 ships PE checkpoints, ERNIE ships a 3B prompt enhancer, LTX has
`enhance_prompt`, MiniMax publishes a prompt-writing SKILL). The Draw Things
path we drive runs none of them: whatever prompt we send is what the model sees.
So the calling LLM **is** the prompt enhancer, and the per-model style guidance
is effectively a distilled vendor rewriter prompt.

The styles are not interchangeable. A 500-word observer caption (Qwen) applied
to Krea 2 wastes the model's strength; a 15-word style phrase (Krea) applied to
ERNIE gets a literal, thin result; tag lists hurt FLUX.2; "masterpiece, 8K"
boosters are explicitly discouraged by Qwen.

## Summary

| Key | Model | Style in one line |
| --- | --- | --- |
| `klein4b` / `klein9b` | FLUX.2 [klein] 4B / 9B | Novelist prose, subject first, lighting explicit, 30–80 words; no negative prompts |
| `dev` | FLUX.2 [dev] | Same prose, plus camera/lens terms, quoted text, hex colours |
| `ernie` | ERNIE Image Base 1.0 | Long, structured, objective frame description; all visible text quoted verbatim |
| `qwen21` | Qwen-Image 2.1 | Observer caption of the finished frame (~400–500 words); edits tag `<imageN>` |
| `krea2` | Krea 2 Turbo | Short (10–30 words), style and palette first; exploration-friendly |
| `h3` / `h3ref` | MiniMax H3 / H3 [ref2va] | Cinematic timeline prose: style → action → camera (type+amplitude+speed) → sound |
| `ltx` | LTX-2.3 22B distilled | Long chronological prose, one paragraph, length matched to the clip |

---

## FLUX.2 [klein] 4B and 9B (`klein4b`, `klein9b`)

Official: [Prompting Guide — FLUX.2 \[klein\]](https://docs.bfl.ai/guides/prompting_guide_flux2_klein),
[FLUX.2 overview](https://docs.bfl.ai/flux_2/flux2_overview),
[klein fast-generation guide](https://help.bfl.ai/articles/8642316687-flux-2-klein-fast-generation-guide).

- **No prompt upsampling.** "\[klein] does not auto-enhance your prompts. What
  you write is what you get — so be descriptive."
- Write like a novelist: "A woman with short, blonde hair is posing against a
  light, neutral background…" beats "woman, blonde, short hair, portrait".
- Structure: Subject → Setting → Details → Lighting → Atmosphere.
- Word order signals priority; front-load the main subject and action.
- Lighting has "the single greatest impact" — name source, quality, direction,
  temperature and how light interacts with surfaces.
- Length: 10–30 words for quick concepts, **30–80 for most production work**,
  80–300+ for complex editorial work.
- Append `Style: … Mood: …` for a consistent aesthetic; hex colours work;
  text in quotes renders well.
- Editing: state what changes and the target state ("Replace the bike with a
  rearing black horse"), never vague instructions like "make it better".
- References: up to 4 (9B and 4B). 9B has the strongest prompt understanding of
  the pair.
- **No negative prompts.**

## FLUX.2 [dev] (`dev`)

Official: [Prompt reference — FLUX.2](https://docs.bfl.ml/guides/prompting_unified_reference),
[Which FLUX.2 model](https://docs.bfl.ai/flux_2/flux2_overview).

- Same prose-first style as klein; no upsampling mentioned for the dev
  open-weights path either — write the full prompt.
- Multi-language works, but English is the most precise.
- Excellent typography: put exact text in quotation marks, front-load it, keep
  strings short.
- Hex colour codes work for brand colours, text and gradients.
- Naming a specific camera/lens gives authentic photographic looks.
- References: recommended max 6 (open weights).
- **No negative prompts.**

## ERNIE Image Base 1.0 (`ernie`)

Official: [Introducing ERNIE-Image](https://ernie.baidu.com/research/posts/ernie-image),
[3B prompt enhancer system prompt](https://github.com/baidu/ERNIE-Image/blob/main/src/pe_prompt.txt).

- "Works best with long, detailed, well-structured prompts." With short
  prompts the model "tends toward a literal, surface-level interpretation — it
  faithfully renders the elements mentioned but won't inject domain knowledge,
  refine the layout, or fill in missing detail."
- The vendor's enhancer targets: an objective description of the final frame,
  image type first (photo, screenshot, poster, UI…), then subject and scene,
  composition, lighting, tone, mood; all visible text transcribed verbatim in
  quotes in its original script; abstract placeholders concretised (say what
  the poster says); no "This is an image of…" meta openings; ≤1000 tokens.
- Baidu explicitly notes stronger LLMs do zero-shot enhancement better than
  their 3B enhancer — the intended use is an agent writing the detailed frame
  description itself.
- Strengths: dense text rendering, complex instruction following, structured
  layouts (posters, manga panels, UI), photographic looks.
- Only one of our image models with a negative-prompt field.

## Qwen-Image 2.1 (`qwen21`)

Official: [QwenLM/Qwen-Image-2.1](https://github.com/QwenLM/Qwen-Image-2.1)
(system prompts in `prompt_rewrite/prompts/`),
[Comfy-Org tutorial](https://docs.comfy.org/tutorials/image/qwen/qwen-image-2-1).

Text-to-image target form (from the official T2I rewriter prompt):

- One long English paragraph, roughly 20 sentences / 400–500 words, describing
  the finished image as if observed: present tense, third person, declarative.
- Opening sentence: medium, style, subject, background/palette (~20 words).
- Inventory the frame with 8–14 positional phrases reaching edges and corners,
  then walk it region by region (background → top band → body → bottom band).
- Every legible string quoted in its original script, with weight/colour/case.
- **No quality boosters** — "masterpiece", "8K", "highly detailed" are
  explicitly forbidden. Observe, don't instruct ("never 'you', 'create',
  'make sure'").
- Editing: attributes are disentangled — change exactly what was named, push it
  to an unmistakable degree, hold everything else at input fidelity.
- Multi-image edits: `<image1>`, `<image2>`… tags are mandatory (single image:
  refer naturally). State each image's role: which is the canvas, which
  supplies material, what is taken from each.
- Upstream also supports native 2K and RGBA output.

## Krea 2 Turbo (`krea2`)

Official: [Krea 2 Turbo docs](https://www.krea.ai/docs/user-guide/features/krea-2-turbo),
[Krea 2 deep dive](https://www.krea.ai/blog/krea-2-deep-dive-walkthrough).

- "Turbo works well with concise prompts, but benefits from clear style,
  palette, and composition notes."
- Style language early: "risograph print, limited palette, bold silhouette".
- Deliberately unopinionated about look — a vague prompt explores a spread of
  styles, including gritty/lo-fi textures most models clean away.
- Positioned for fast iteration, expressive illustration and graphic-design
  exploration; photorealism and polish are Krea 2 Medium/Large territory.
- The web style references (up to 4), moodboards and generative sliders are
  Krea platform features — **not available through the Draw Things path**
  (our preset has `refs: 0`).

## MiniMax H3 and H3 [ref2va] (`h3`, `h3ref`)

Official: [VIDEO_PROMPT_WRITING_GUIDE_base_en.md](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md),
[ref2va guide](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md),
[official prompt-writing skill](https://github.com/MiniMax-AI/MiniMax-H3/blob/main/skills/h3-prompt-writing/SKILL.md).

- Rewriter output has three sections: `integrated_multimodal_description`,
  `overall_soundscape`, `non_diegetic_music` (Ref2VA uses six sections with
  `subject_definitions`, `summary`, `retention_analysis`).
- Timeline: `[Shot 1]` has no timestamp; later shots use
  `[Shot N] At MM:SS.mmm, the camera cuts to…`.
- Camera motion = type + amplitude + speed, written as natural English inside
  the shot ("The camera pushes in with small amplitude at slow speed…").
- Audio is first-class: ambience and physical sounds in `overall_soundscape`,
  score audible only to the audience in `non_diegetic_music`; dialogue as
  `<d>[Language] …</d>` with `(S1)` speaker IDs.
- I2VA: `<Picture 1>` is the actual first frame; structure anchor → action
  onset → continuous development → result.
- Ref2VA: reference labels `<Subject N>` / `<Picture N>` keep one meaning
  across all sections; state roles explicitly; generation prompts run
  350–500 words.

## LTX-2.3 22B distilled (`ltx`)

Official: [LTX-2.3 prompt guide](https://ltx.io/model/model-blog/ltx-2-3-prompt-guide),
[LTX-2 prompting guide](https://ltx.io/blog/prompting-guide-for-ltx-2),
[Lightricks/LTX-2](https://github.com/Lightricks/LTX-2).

- "LTX-2.3 responds best to long, detailed prompts"; the 2.3 text connector is
  significantly more responsive to prompt detail.
- Match prompt length to clip length: "a short prompt for a long video often
  results in the model rushing through the described action."
- Structure: establish the shot (cinematography terms) → set the scene
  (lighting, palette, texture, atmosphere) → action as a natural sequence →
  character (physical cues, not emotion labels) → camera movement relative to
  the subject → audio (ambience, voice quality, dialogue in quotes).
- One flowing paragraph, present tense; match detail to shot scale.
- I2V: describe the motion and transition, not the static contents of the
  input image.

---

## How this maps into the registry

Each `gen.MODELS` entry now carries:

- `use_when` — one clause for the always-visible tool docstring: when this
  model is the right pick.
- `avoid` — the one thing it is bad at (or the better alternative).
- `prompt_gist` — the one-clause prompt hint for the docstring.
- `prompt_style` — the full distilled style rule, surfaced by `guide` and
  `status` (`models_report()`), this document holding the evidence.

`server.py` renders the registry into the `generate` / `transform` / `video`
docstrings at import time, so the docstrings cannot drift from the registry.

## Open verification items

1. **Picture tags through the Draw Things path.** Qwen 2.1 expects `<imageN>`
   and H3 ref2va expects `<Picture N>`. Our engine passes references as
   moodboard images; it is not yet verified whether the app injects the tags
   or the prompt text must carry them. Until checked, `prompt_style` for qwen21
   says to address `<image1>…` in order — revisit once the app behaviour is
   confirmed.
2. **LTX audio.** The LTX-2 family is an audio-video model upstream; whether
   the distilled Draw Things path renders audio is unverified, so `ltx`'s
   metadata does not promise it (unlike `h3`).
3. **Krea style references.** Krea supports up to 4 style references in its
   platform; the Draw Things preset exposes none (`refs: 0`). Not a prompt
   issue — a capability boundary to keep in mind before suggesting refs.
4. **ERNIE steps.** Upstream SFT guidance is ~50 steps; our preset runs 30
   (Turbo runs 8). Not changed here — only relevant when judging quality.

## Sources

- BFL — [FLUX.2 [klein] prompting guide](https://docs.bfl.ai/guides/prompting_guide_flux2_klein), [Prompt reference (FLUX.2 all variants)](https://docs.bfl.ml/guides/prompting_unified_reference), [FLUX.2 overview](https://docs.bfl.ai/flux_2/flux2_overview), [klein fast-generation guide](https://help.bfl.ai/articles/8642316687-flux-2-klein-fast-generation-guide)
- Baidu — [Introducing ERNIE-Image](https://ernie.baidu.com/research/posts/ernie-image), [baidu/ERNIE-Image](https://github.com/baidu/ERNIE-Image)
- Alibaba Qwen — [QwenLM/Qwen-Image-2.1](https://github.com/QwenLM/Qwen-Image-2.1), [Comfy-Org Qwen-Image 2.1 tutorial](https://docs.comfy.org/tutorials/image/qwen/qwen-image-2-1)
- Krea — [Krea 2 Turbo](https://www.krea.ai/docs/user-guide/features/krea-2-turbo), [Krea 2 prompting walkthrough](https://www.krea.ai/blog/krea-2-deep-dive-walkthrough)
- MiniMax — [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3), [H3 open-source announcement](https://www.minimax.io/news/minimax-h3-open-source), [H3 prompt-writing skill](https://github.com/MiniMax-AI/MiniMax-H3/blob/main/skills/h3-prompt-writing/SKILL.md)
- Lightricks — [LTX-2.3 prompt guide](https://ltx.io/model/model-blog/ltx-2-3-prompt-guide), [LTX-2 prompting guide](https://ltx.io/blog/prompting-guide-for-ltx-2), [Lightricks/LTX-2](https://github.com/Lightricks/LTX-2)
