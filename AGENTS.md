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

CI tests the oldest supported ComfyUI, `COMFYUI_REF` in `.github/workflows/ci.yml`,
matching `requires-comfyui` in `pyproject.toml`. Raise both together when
using newer core APIs.

Publishing and remote pushes require user authorization.
