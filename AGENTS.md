# Agent guidance

This is the standalone ComfyUI H3 Regenerate pack: Open-H3-Regenerate-2K
refinement of MiniMax H3 latents with fixed sampling plans. Keep registered
node IDs stable; saved workflows refer to them.

Execution never depends on free memory or other running models: no node may
choose windows, tiles, precision or fallbacks from memory state, retry with
other settings, or reach into ComfyUI's loaded-model registry. Plans are
widget values, reported by `H3RegeneratePlanReport`. Prefer core nodes;
add a node here only for what core ComfyUI lacks.

Do not copy code from ComfyUI-DaSiWa-Nodes (GPLv3); this pack is MIT. The 2D
upscaler follows LBH-123-AI's MIT code; keep `THIRD_PARTY_NOTICES.md` current.
Do not bundle weights; discover them through `folder_paths`.

Use the bno84 Git identity and signed conventional commits. Commit bodies
explain the change, then `### Why` and relevant `### Testing` notes.
Append `Assisted-by: MODEL-ID` when creating or significantly changing commits.
Do not add redundant Co-Authored-By lines for agents.

Run the tests on CPU with ComfyUI on `PYTHONPATH`:
`python -m unittest discover -s tests -v`. Optional checks use real files:
`H3_2D_UPSCALER` and `H3_3D_UPSCALER` (upscaler checkpoints), `LBH_UPSCALER_PATH` (upstream checkout,
compared output) and `H3_REFINER_LORA` (converted LoRA).

CI tests the oldest supported ComfyUI, `COMFYUI_REF` in `.github/workflows/ci.yml`,
matching `requires-comfyui` in `pyproject.toml`. Raise both together when
using newer core APIs.

Publishing and remote pushes require user authorization.
