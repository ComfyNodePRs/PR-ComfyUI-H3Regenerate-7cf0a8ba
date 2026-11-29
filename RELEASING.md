# Releasing

Releases are tag-driven. `.github/workflows/ci.yml` runs the checks on every
push and pull request. A pushed `v*` tag also publishes to the
[Comfy Registry](https://registry.comfy.org/publishers/bno84), after the checks
pass. Publishing and pushes need the maintainer's go-ahead.

## Before the first release

- Check that the icon URL in `pyproject.toml` resolves once `docs/icon.png`
  is on `main`.

## One-time setup

Create a personal access token on the Registry publisher page. Add it to this
repository as an Actions secret named `REGISTRY_ACCESS_TOKEN` (Settings →
Secrets and variables → Actions).

## Release

1. Set the new version in `pyproject.toml` (`X.Y.Z`, semantic versioning).
   Commit it, e.g. `build(release): prepare X.Y.Z`.
2. Push `main`: `git push origin main`. Wait for CI to pass on that exact
   commit before tagging. If another commit is added, wait for its CI too.
3. Create a signed, annotated tag on the tested commit. Its message becomes
   the Registry changelog:

   ```bash
   git tag -s vX.Y.Z -m "Short summary

   Longer notes for the Registry's Updates section."
   ```

4. Push only the tag: `git push origin vX.Y.Z`. The tag workflow repeats
   the checks and publishes only after they pass.

## What CI checks before publishing

- The tag matches the `pyproject.toml` version.
- `comfy node validate`: Registry metadata and comfy-cli's security scan.
  The scan's rules (`exec`, `eval`, one-line multi-statements) fail here,
  although comfy-cli itself only warns for now.
- Python unit tests against ComfyUI on CPU, on Python 3.10 and 3.12, with
  random weights: no model downloads. The 2D upscaler port is compared against
  LBH-123-AI's implementation at `LBH_UPSCALER_REF`.
- Node IDs, inputs, defaults and outputs match `tests/schema.json`. Saved
  workflows depend on them. After a deliberate change, regenerate it with
  `H3REGENERATE_UPDATE_SCHEMA=1` and mention the change in the tag message.
- ComfyUI loads the pack on CPU: no import failure, all node types register,
  and the template browser route answers. Nodes the example workflows use from
  ComfyUI, this pack and Video Finish (`VIDEOFINISH_REF`) must exist; other
  packs' nodes are only reported. Every backend node needs a pack entry
  (`cnr_id`).

Not covered by CI: GPU runs, the real model files, and the
ComfyUI-Minimax-H3-Continuation and FixedSoundtrack nodes used by the two-clip
template. Before a release that touches sampling, upscaling, tiling or the
templates:

- Run the opt-in tests with the real weights: `H3_2D_UPSCALER` (2d_conv_v1),
  `H3_3D_UPSCALER` (3d_conv_v1) and `H3_REFINER_LORA` (the converted
  Open-H3-Regenerate-2K LoRA).
- Run both example workflows on a GPU and check the plan report and the
  refined video.

The ComfyUI version tested is `COMFYUI_REF` in the workflow. Keep it equal to
`requires-comfyui` in `pyproject.toml` when raising either.

If a check fails, nothing is published. Fix it, then move the tag
(`git tag -d vX.Y.Z`, `git push origin :refs/tags/vX.Y.Z`) and push again.
Treat a published version as final; release fixes as a new version.
