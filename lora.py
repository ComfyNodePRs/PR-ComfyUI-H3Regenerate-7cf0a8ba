"""Strict refiner LoRA: every LoRA layer must patch the plain H3 model, or nothing runs.

The core LoRA loaders log unmatched keys and continue, so a Diffusers-keyed
Open-H3-Regenerate LoRA would silently refine without the refiner. This loader
refuses partial matches and a model that already carries weight patches, which
would double-apply the Turbo/Sharp parts merged into the refiner LoRA.
"""

import hashlib

ADAPTER_SUFFIXES = (
    ".lora_A.weight", ".lora_B.weight", ".lora_up.weight", ".lora_down.weight", ".lora_mid.weight",
    ".lora_A.default.weight", ".lora_B.default.weight", ".lora_A", ".lora_B",
    ".alpha", ".dora_scale", ".diff", ".diff_b", ".set_weight", ".w_norm", ".b_norm",
)


def lora_layers(sd):
    """Layer names a LoRA state dict patches, in sorted order; raises on unrecognized keys."""
    layers, unknown = set(), []
    for key in sd:
        suffix = next((s for s in ADAPTER_SUFFIXES if key.endswith(s)), None)
        if suffix is None:
            unknown.append(key)
        else:
            layers.add(key[:-len(suffix)])
    if unknown:
        raise ValueError("Unrecognized LoRA keys, e.g. {}".format(unknown[:3]))
    return sorted(layers)


def strict_patches(model, sd):
    """Native patches for every layer of the LoRA, or a ValueError naming the unmatched ones."""
    import comfy.lora
    import comfy.lora_convert
    sd = comfy.lora_convert.convert_lora(sd)
    layers = lora_layers(sd)
    if any(layer.startswith(("transformer.", "transformer_blocks.")) for layer in layers):
        raise ValueError("This LoRA has Diffusers keys. Convert it to native MiniMax H3 keys first.")
    key_map = comfy.lora.model_lora_keys_unet(model.model, {})
    unmatched = [layer for layer in layers if layer not in key_map]
    if unmatched:
        raise ValueError("{} of {} LoRA layers match no layer of this model, e.g. {}".format(
            len(unmatched), len(layers), unmatched[:3]))
    patches = comfy.lora.load_lora(sd, {layer: key_map[layer] for layer in layers}, log_missing=False)
    if len(patches) != len(layers):
        raise ValueError("Only {} of {} LoRA layers loaded as patches".format(len(patches), len(layers)))
    return patches


def file_sha256(path, chunk=1 << 23):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


class H3RegenerateLoraLoader:
    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths
        return {"required": {
            "model": ("MODEL", {"tooltip": "Plain native MiniMax H3 model, straight from its loader. Keep Turbo/Sharp LoRAs on the base branch only."}),
            "lora_name": (folder_paths.get_filename_list("loras"), {
                "tooltip": "Open-H3-Regenerate-2K LoRA converted to native H3 keys."}),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                                   "tooltip": "1 matches the reference recipe."}),
        }}

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "report")
    FUNCTION = "load"
    CATEGORY = "loaders/H3 Regenerate"
    DESCRIPTION = ("Patches a clone of a plain MiniMax H3 model with the refiner LoRA. Fails when any LoRA layer "
                   "does not match, or when the model already has weight patches.")

    def load(self, model, lora_name, strength):
        import comfy.model_base
        import comfy.utils
        import folder_paths
        if not isinstance(model.model, comfy.model_base.MiniMaxH3):
            raise ValueError("H3 Regenerate LoRA Loader needs a native MiniMax H3 model")
        if model.patches:
            raise ValueError("The model already has {} patched weights. Connect the plain model loader: the "
                             "refiner LoRA already contains its Turbo/Sharp parts.".format(len(model.patches)))
        path = folder_paths.get_full_path_or_raise("loras", lora_name)
        patches = strict_patches(model, comfy.utils.load_torch_file(path, safe_load=True))
        patched = model.clone()
        applied = patched.add_patches(patches, strength)
        if len(applied) != len(patches):
            raise ValueError("Only {} of {} LoRA patches applied to the model".format(len(applied), len(patches)))
        report = "H3 refiner LoRA {} sha256={} layers={} strength={:g}".format(
            lora_name, file_sha256(path), len(patches), strength)
        return (patched, report)
