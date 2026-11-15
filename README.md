<!--
Describe the pack as it is now: key features, usage and caveats.
This is not a changelog. Replace outdated text instead of appending to it.
-->

# H3 Regenerate for ComfyUI

Refine a finished MiniMax H3 video with the
[Open-H3-Regenerate-2K](https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K)
recipe: a learned latent upscale, then three Euler steps at CFG 1 with the
refiner LoRA. The draft's audio is kept exactly.

One **H3 Regenerate Plan** node turns a few named settings into the whole
refinement plan: upscale size, noise schedule, refiner noise, temporal windows
and spatial tiles. The plan is fixed by those settings and never changes with
free memory or other running models. It is reported with a hash, so runs can
be compared.

Ref2VA conditioning, sampling, the learned upscale node, temporal context
windows and AV latent handling are core ComfyUI.

## Install

Requires ComfyUI **0.44.0+**, the first release with MiniMax H3 Context
Windows and MiniMax H3 Latent Upscale With Model, and
[Video Finish](https://github.com/bno84/ComfyUI-VideoFinish) for the example
workflow's saver.

## Nodes

- **H3 Regenerate Plan**: takes the refiner model, the draft latent and the
  workflow's seed, and outputs the model with windows and tiles applied, the
  sigmas, the refiner noise, the upscale width and height, and a report.
  - `target`: short edge after upscaling (1080p = 1088, 2K = 1440, 4K = 2176
    px). The draft's aspect is kept on the 32 px grid, so a 768×1152 draft
    becomes 1440×2176. Crop after decode if needed. `custom` takes the short
    edge from `short_edge` (a multiple of 32): refine at the output size so no
    refined detail is scaled away afterwards.
  - `sigma_schedule`, `strength`, `steps`: the noise levels the refiner goes
    through. Refining mixes noise into the upscaled draft up to `strength` (σ,
    0 = clean, 1 = pure noise) and removes it again in `steps` passes. Lower
    strength keeps more of the draft. `release 3 steps` is upstream's measured
    default (0.909375, 0.857, 0.667, 0) and ignores the other two.
    `shift-6 grid` derives the levels from strength and steps with upstream's
    rule; upstream uses 0.7 with 2 steps, and 0.6 for a second 4K pass.
  - `seed`: the draft samples with the seed, refinement with seed + 1.
  - `windows`, `window_overlap`, `fuse_method`, `freenoise`: see Windows below.
    The window length is derived from the count.
  - `clip_windows` (optional): refine a continuation draft in its clips' own
    windows; see Clip windows below.
  - `tile_columns`, `tile_rows`, `tile_overlap`: the tile size is derived from
    the grid.
- **H3 Regenerate Clip Windows**: one node per drafted clip, chained through
  `previous`, for the plan's `clip_windows`. The first clip takes its total
  frames; each continuation takes its new frames and its hidden overlap.
- **Load H3 Latent Upscale Model (2D/3D)**: loads either MiniMax H3 latent
  upscaler for the core **MiniMax H3 Latent Upscale With Model** node; pick it
  by `model_name`.
  - **2D** (LBH-123-AI `2d_conv_v1`, the example's default) runs on this pack's
    port; the core loader does not read it. `sharpness` is the upstream tier
    (1 closest to the source, 6 sharpest). `chunk_frames` runs long clips in
    slabs with the exact 24-frame temporal halo; the result matches the
    whole-clip pass.
  - **3D** (`3d_conv_v1`, upstream's recipe) goes to the core loader
    unchanged. ComfyUI runs it in 16-frame slabs that keep the clip-wide
    normalization exact, so it fits where a whole-clip pass would not. For a
    141-frame clip to 1440×2176, ComfyUI's own estimate is about 2.3 GB of
    working memory at bf16, plus 0.7 GB of weights. It has no sharpness tiers,
    and the 2D-only settings must stay at their defaults.
- **H3 Regenerate LoRA Loader (strict)**: patches a clone of the plain H3 model.
  It fails if any LoRA layer does not match, so a Diffusers-keyed LoRA cannot
  silently refine without the refiner. Turbo and non-Turbo checkpoints both
  work: according to its author, the Turbo/Sharp parts merged into the refiner
  LoRA change only 1-11% of some weights. Patches already on the model are
  counted in the report.
- **H3 Regenerate Spatial Tiles** and **H3 Regenerate Plan Report**: the
  low-level pieces of the plan, for setting tiles in pixels and windows with
  the core **MiniMax H3 Context Windows** node yourself. The report lists the
  windows and tiles a model will sample a latent with, and refuses
  step-dependent context schedules.
- **H3 Save AV Latent** / **H3 Load AV Latent**: lossless checkpoints of a joint
  video+audio latent with tensor hashes, which the core latent nodes cannot
  store. The loader lists `input/` and `output/latents/` and refuses a file
  that no longer matches its hashes.

## Workflow

Open **H3 Regenerate - Ref2VA draft, upscale, refine** under **ComfyUI-H3Regenerate** in the
template browser. `example_workflows/api/` has the same graph in API format, for scripted submission.
It runs:

1. Native Ref2VA draft with the Turbo model and the top-level seed, saved as
   an AV latent checkpoint and a draft video.
2. Learned upscale to the planned size, 1440×2176 for this draft (checkpoint
   saved), with the draft's audio frozen by a zero noise mask.
3. Refinement on the same model, without the base sigma shift: strict LoRA,
   then the plan with upstream's release sigmas, 2 windows overlapping by 12
   tokens and 2×2 tiles (800×1152, 128 px overlap), Euler, CFG 1.
4. Concat AV Latent puts the draft's audio latent back unchanged. The audio is
   decoded once and used for both videos, saved as WebM (VP9, Opus) for
   browser playback.

Each stage is one native subgraph with all its settings promoted onto the
node: models, draft, draft video, upscale, and refine with the final decode.
Open a subgraph to see its nodes. The seed, reference image, LoRA loader, plan,
plan summary and savers stay at the top level, so their uploads, reports and
previews show. The draft subgraph also has optional `<Video 1>` and `<Audio 1>`
reference sockets; open it to add more references.

Replace the reference image and prompt. Plan settings and LoRA strength do not
invalidate the draft in ComfyUI's cache; the seed does, since the draft uses
it too. Load a saved checkpoint with H3 Load AV Latent to refine again without
re-running earlier stages.

## Windows

H3 packs video into latent tokens: the first token of each 5-token chunk holds
1 frame and the other four hold 4, so 5 tokens are 17 frames and 141 frames are
42 tokens. Windows hold 5n + 2 tokens and overlap by 5m + 2, so each one starts
on a chunk and the model sees it as an ordinary clip.

With 2 windows overlapping by 12 tokens, a 42-token clip gets windows of 27
tokens at [0, 27) and [15, 42). At every step each window is run through the
model with its slice of the audio and noise, the predictions are blended in
the overlap (`pyramid` weighs each window towards its centre), and the sampler
steps on the result. Both sides of an overlap keep adjusting to each other,
unlike continuation, where the earlier clip is final and pinned. `freenoise`
correlates the starting noise of overlapping windows. Spatial tiles split each
window's forward the same way, so a step costs windows × tiles forwards.

Upstream refines a whole 124-frame clip in one window without tiles; windows
and tiles here only save memory. `windows` 1 with a 1×1 grid matches upstream.

To use the 3D upscaler, select its checkpoint in the upscale loader.

## Clip windows

A continuation draft samples clip 1 over its own frames, then each later clip
over a window that starts its hidden overlap before the previous clip ends.
Each clip has its own prompt, and H3 starts every window's timeline at 0. To
refine such a draft as one latent, chain one H3 Regenerate Clip Windows node
per clip into the plan, and combine the clips' conditionings in the same order
with Conditioning (Combine). The plan then samples exactly the drafted windows,
each with its own clip's conditioning, and fuses them over the hidden overlaps
at every step. For clips of 345 frames and 340 new frames with a 39-frame
overlap, the windows are frames 0–345 and 306–685. Prompt timestamps and
first/last-frame anchors stay where the draft had them, and the join has no
seam.

The windows may differ in length. Core assigns the conditionings by window
centre; the plan refuses clips so uneven that a window would get another
clip's conditioning. FreeNoise stays off, because its shuffles assume one
window length.

For the refiner, give each clip its own Ref2VA conditioning at the refine
size with `ref_image_size` max. The draft's conditioning matches the
references to the draft's pixel area, which hides their fine detail from the
refiner.

## Caveats

- Temporal windows are fused at every step by core context windows, not run
  one after another. Their overlap and `fuse_method` set the transition.
- Memory estimates for loading the model still count the whole latent, as with
  core context windows on H3, so more weights may be offloaded than a single
  tile needs. This changes speed, never the plan.
- ControlNet-style patches that read the full latent size are not tile-aware.
- Upstream refines against encoded silence for the audio stream. This
  workflow freezes the draft's own audio instead, which keeps the video
  conditioned on the soundtrack.

## Licensing

MIT, see `LICENSE`. The 2D upscaler architecture is adapted from LBH-123-AI's
MIT-licensed code; see `THIRD_PARTY_NOTICES.md`. Model weights are not
included. The refiner LoRA and H3 models have their own licences.
