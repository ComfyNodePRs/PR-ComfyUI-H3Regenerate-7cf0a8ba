<!--
Describe the pack as it is now: key features, usage and caveats.
This is not a changelog. Replace outdated text instead of appending to it.
-->

# H3 Regenerate for ComfyUI

Refine a finished MiniMax H3 video with the
[Open-H3-Regenerate-2K](https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K)
recipe: a learned latent upscale, then three Euler steps at CFG 1 with the
refiner LoRA. The draft's audio is kept exactly.

The sampling geometry is a fixed plan you set: temporal windows and spatial
tiles never change with free memory or other running models. A Plan Report
lists every window and tile with a hash, so runs can be compared.

Everything except these nodes is core ComfyUI: Ref2VA conditioning, sampling,
the learned upscale node, temporal context windows and AV latent handling.

## Install

Requires ComfyUI **0.44.0+**, the first release with MiniMax H3 Context
Windows and MiniMax H3 Latent Upscale With Model, and
[Video Finish](https://github.com/bno84/ComfyUI-VideoFinish) for the example
workflow's saver.

## Nodes

- **Load H3 2D Latent Upscale Model**: loads LBH-123-AI's
  `minimax_h3_latent_upscaler_2d_conv_v1` for the core **MiniMax H3 Latent
  Upscale With Model** node, which only loads the 3D checkpoint itself.
  `sharpness` is the upstream tier (1 closest to the source, 6 sharpest).
  `chunk_frames` runs long clips in slabs with the exact 24-frame temporal
  halo; the result matches the whole-clip pass.
- **H3 Regenerate LoRA Loader (strict)**: patches a clone of the plain H3 model.
  It fails if any LoRA layer does not match, so a Diffusers-keyed LoRA cannot
  silently refine without the refiner. Turbo and non-Turbo checkpoints both
  work: according to its author, the Turbo/Sharp parts merged into the refiner
  LoRA change only 1-11% of some weights. Patches already on the model are
  counted in the report.
- **H3 Regenerate Spatial Tiles**: runs every H3 forward on a fixed grid of
  overlapping tiles and blends them at each step with linear ramps. Each tile
  gets the same references and the window's whole audio. Keyframe guides
  encoded at the target size are cropped with the tile; guides at another
  size are refused. Put it after core **MiniMax H3 Context Windows**; together
  they run windows × tiles forwards per step.
- **H3 Regenerate Plan Report**: lists the windows (latent tokens, frames,
  audio frames) and tiles the model will sample a latent with, the forward
  count, and a `plan_sha256`. It refuses step-dependent context schedules.
- **H3 Save AV Latent** / **H3 Load AV Latent**: lossless checkpoints of a joint
  video+audio latent with tensor hashes, which the core latent nodes cannot
  store. The loader lists `input/` and `output/latents/` and refuses a file
  that no longer matches its hashes.

## Workflow

Open **H3 Regenerate - Ref2VA draft, upscale, refine** under **ComfyUI-H3Regenerate** in the
template browser. `example_workflows/api/` has the same graph in API format, for scripted submission.
It runs:

1. Native Ref2VA draft with the Turbo model, saved as an AV latent checkpoint and a draft video.
2. Learned upscale to 1440×2176 (checkpoint saved), with the draft's audio frozen by a zero noise mask.
3. Refinement on the same model, without the base sigma shift: strict LoRA, MiniMax H3 Context Windows
   (90 frames, 39 overlap: two windows over 141 frames), 800×1152 portrait tiles with
   128 px overlap, the published sigmas `0.909375, 0.857142…, 0.666666…, 0`,
   Euler, CFG 1 and its own noise seed.
4. Concat AV Latent puts the draft's audio latent back unchanged. The audio is
   decoded once and used for both videos.

Replace the reference image and prompt. Load a saved checkpoint with H3 Load
AV Latent to refine again without re-running earlier stages. Refinement
settings, its seed and LoRA strength are separate inputs, so changing them
does not invalidate the draft in ComfyUI's cache.

For the 3D upscaler, use the core Load Latent Upscale Model with the 3D
checkpoint instead; it runs the whole clip at once.

## Caveats

- Temporal windows are fused at every step by core context windows, not run
  one after another. Their overlap and `fuse_method` set the transition.
- Memory estimates for loading the model still count the whole latent, as with
  core context windows on H3, so more weights may be offloaded than a single
  tile needs. This changes speed, never the plan.
- ControlNet-style patches that read the full latent size are not tile-aware.

## Licensing

MIT, see `LICENSE`. The 2D upscaler architecture is adapted from LBH-123-AI's
MIT-licensed code; see `THIRD_PARTY_NOTICES.md`. Model weights are not
included. The refiner LoRA and H3 models have their own licences.
