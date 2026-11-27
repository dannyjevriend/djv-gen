# Third-party notices

This package's own code and documentation are MIT-licensed (see `LICENSE`).
It installs and calls third-party software at runtime.

## drawthings-py

- Package: `drawthings-py[ffmpeg]==0.4.0`
- Project: https://github.com/kcjerrell/drawthings-py
- License: GPL-3.0-only

The server invokes `drawthings_py` as a separate Python package in an isolated
virtual environment; it does not vendor or modify the library's source. Review
the GPL-3.0 terms before redistributing a bundle that includes the installed
package.

The installer pins `drawthings-py==0.4.0` and lets `uv` or `pip` resolve its
dependencies (betterproto, flatbuffers, fpzip, grpclib, numpy, pillow,
strictyaml, tqdm, imageio-ffmpeg). Each carries its own license.

## Model presets

The files under `presets/` are copies of community configurations from
[drawthingsai/community-models](https://github.com/drawthingsai/community-models)
with their LoRA lists cleared, plus settings-only recipes for the LoRAs listed
in `gen.LORAS`. Each preset records its own `source` and `commit` fields.

## LoRAs

The settings-only recipes are ours; the adapter weights are not included. They
are installed through the Draw Things app. The named adapters come from
[fal/FLUX.2-dev-Turbo](https://huggingface.co/fal/FLUX.2-dev-Turbo),
[lightx2v/Qwen-Image-2.1-Lightning](https://huggingface.co/lightx2v/Qwen-Image-2.1-Lightning),
[pdmd2026/pdmd_4NFE_lora](https://huggingface.co/pdmd2026/pdmd_4NFE_lora), and
[TheDivergentAI/Krea2-Turbo-Distill-8step-LoRA](https://huggingface.co/TheDivergentAI/Krea2-Turbo-Distill-8step-LoRA).
The MiniMax H3 first/last-frame LoRA ships through the Draw Things model list.
Each source carries its own license.

## Model names

FLUX.2 is a model family from Black Forest Labs. ERNIE Image is from Baidu.
Qwen Image is from Alibaba's Qwen team, Krea 2 from Krea.ai. MiniMax H3 and
LTX-2.3 are named by their respective publishers. Draw Things is
an application by Draw Things, Inc. This skill is not affiliated with or
endorsed by any of them. Model weights are not included; they are downloaded
and stored by the Draw Things app.
