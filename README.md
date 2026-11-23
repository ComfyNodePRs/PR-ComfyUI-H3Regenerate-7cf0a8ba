<!--
Describe the pack as it is now: key features, usage and caveats.
This is not a changelog. Replace outdated text instead of appending to it.
-->

# H3 Regenerate for ComfyUI

Refine a finished MiniMax H3 video with the
[Open-H3-Regenerate-2K](https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K)
recipe: a learned latent upscale, then a few Euler steps at CFG 1 with the
refiner LoRA. The draft's audio is kept exactly.

- **One plan node** turns a few named settings into the whole refinement:
  upscale size, noise schedule, refiner noise, temporal windows and spatial
  tiles.
- **Reproducible**: the plan depends only on its settings, never on free
  memory or other loaded models. It is reported with a hash, so runs can be
  compared.
- **Fits in less memory**: windows and tiles split each sampling step, and
  both upscalers run long clips in slabs that match a whole-clip pass.
- **Seamless continuation drafts**: multi-clip drafts are refined as one
  latent, in the windows they were drafted in.
- **Mostly core ComfyUI**: Ref2VA conditioning, sampling, the learned upscale,
  context windows and AV latent handling are core nodes.

## Install

Requires ComfyUI **0.44.0+** and, for the example workflow's saver,
[Video Finish](https://github.com/bno84/ComfyUI-VideoFinish).

## Nodes

Each node documents its inputs in its tooltips. All nodes are beta: their
inputs may still change.

- **H3 Regenerate Plan**: takes the refiner model, the draft latent and the
  workflow's seed. It outputs the model with windows and tiles applied, the
  sigmas, the refiner noise, the upscale size and a report. The draft's aspect
  is kept, and the sigma schedule is either upstream's release steps or
  derived from a strength and step count.
- **H3 Regenerate Clip Windows**: one node per drafted clip, chained into the
  plan; see Clip windows below.
- **Load H3 Latent Upscale Model (2D/3D)**: loads either latent upscaler for
  the core **MiniMax H3 Latent Upscale With Model** node. The 2D model
  (LBH-123-AI, with sharpness tiers) runs on this pack's port, since the core
  loader does not read it. The 3D model (upstream's recipe) goes to the core
  loader unchanged.
- **H3 Regenerate LoRA Loader (strict)**: fails if any LoRA layer does not
  match, so a wrongly keyed LoRA cannot silently refine without the refiner.
  Turbo and non-Turbo checkpoints both work.
- **H3 Regenerate Spatial Tiles** and **H3 Regenerate Plan Report**: the
  low-level pieces of the plan, for setting tiles and core context windows
  yourself.
- **H3 Save AV Latent** / **H3 Load AV Latent**: lossless, hash-checked
  checkpoints of a joint video+audio latent, which the core latent nodes
  cannot store.
- **H3 Wait For Saved Video**: passes a latent on only after a saver's `saved`
  video is written, so a failed refine still leaves the draft video on disk.

## Workflow

Open **H3 Regenerate - Ref2VA draft, upscale, refine** under
**ComfyUI-H3Regenerate** in the template browser. It runs:

1. A native Ref2VA draft with the Turbo model, saved as an AV latent
   checkpoint and a draft video.
2. The learned upscale to the planned size, with the draft's audio frozen.
3. Refinement on the same model with the strict LoRA and the plan.
4. Decode, with the draft's audio latent put back unchanged.

Each stage is one subgraph with its settings promoted onto the node. Replace
the reference image and prompt to start.

Plan settings and LoRA strength do not invalidate the cached draft. The seed
does, since the draft uses it too. Load a saved checkpoint with H3 Load AV
Latent to refine again without re-running earlier stages.

**H3 Regenerate - two Ref2VA clips, refine in clip windows** drafts two clips
on one song, then refines the joined draft at the output size in its clip
windows. Each clip keeps its own reference and prompt. It also needs
[ComfyUI-Minimax-H3-Continuation](https://github.com/ttulttul/ComfyUI-Minimax-H3-Continuation)
and [FixedSoundtrack](https://github.com/bno84/ComfyUI-FixedSoundtrack). Load
the song and both references, and write each clip's prompt on its subgraph.
Refinement waits until the draft video is saved.

## Windows and tiles

At every step each temporal window is run through the model with its slice of
the audio and noise. The predictions are blended in the overlaps and the
sampler steps on the result, so both sides of an overlap keep adjusting to
each other. Spatial tiles split each window's forward the same way, so a step
costs windows × tiles forwards.

Windows are aligned to H3's latent chunks, so the model sees each one as an
ordinary clip.

Upstream refines a whole clip in one window without tiles; 1 window with a
1×1 grid matches it. Attention grows with the square of window length, but
overlaps are computed twice. On a 42-token clip, two windows overlapping by
12 tokens cost slightly more than one window; overlapping by 2, about a fifth
less.

## Clip windows

A continuation draft samples each later clip over a window that starts a
hidden overlap before the previous clip ends, each with its own prompt. To
refine such a draft as one latent:

- Chain one H3 Regenerate Clip Windows node per clip into the plan.
- Combine the clips' conditionings in the same order with Conditioning
  (Combine).
- Give each clip its own Ref2VA conditioning at the refine size with
  `ref_image_size` max. The draft's conditioning matches the references to the
  draft's pixel area, which hides their fine detail from the refiner.

The plan then samples exactly the drafted windows, each with its own clip's
conditioning, and fuses them over the hidden overlaps. Prompt timestamps and
first/last-frame anchors stay where the draft had them, and the join has no
seam.

The plan refuses clips so uneven that a window would get another clip's
conditioning. FreeNoise stays off with clip windows.

## Caveats

- Memory estimates for loading the model still count the whole latent, so more
  weights may be offloaded than a single tile needs. This changes speed, never
  the plan.
- ControlNet-style patches that read the full latent size are not tile-aware.
- Upstream refines against encoded silence for the audio stream. This
  workflow freezes the draft's own audio instead, which keeps the video
  conditioned on the soundtrack.
- The 3D upscaler has no sharpness tiers; leave the 2D-only settings at their
  defaults when using it.

## Licensing

MIT, see `LICENSE`. The 2D upscaler architecture is adapted from LBH-123-AI's
MIT-licensed code; see `THIRD_PARTY_NOTICES.md`. Model weights are not
included. The refiner LoRA and H3 models have their own licences.
