"""MiniMax H3 2D latent upscaler (LBH-123-AI `2d_conv_v1`) as a native latent upscale model.

ComfyUI's Load Latent Upscale Model recognises the 3D H3 checkpoint only. This
loader builds the 2D release on `comfy.ops` layers under a native
CoreModelPatcher, so ComfyUI's model management loads and offloads it, and the
native MiniMax H3 Latent Upscale With Model node runs it unchanged.

Architecture adapted from https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler
(MIT, Copyright (c) 2026 LBH-123-AI); see THIRD_PARTY_NOTICES.md. Only the plain
`2d_conv_v1` layout is supported: no coordinate channels, SE, large-kernel,
post-upsample or learned-upsample branches.
"""

import hashlib
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

STATE_PREFIX = "resizer."
TEMPORAL_EVERY = 2
FOURIER_FREQUENCIES = 16
SHARPNESS_TIERS = 6


def _is_2d_checkpoint(sd):
    return "resizer.conv_in.weight" in sd and "temporal_blocks.0.dwconv.weight" in sd


def detect_config(sd):
    """Read the 2d_conv_v1 hyperparameters from a state dict, or raise."""
    if not _is_2d_checkpoint(sd):
        raise ValueError("Not an H3 2D latent upscaler: expected resizer.conv_in.weight and temporal_blocks.0.dwconv.weight")
    conv_in = sd["resizer.conv_in.weight"]
    embed = sd["resizer.embed.linear.0.weight"]
    temporal = sd["temporal_blocks.0.dwconv.weight"]
    if conv_in.ndim != 4 or conv_in.shape[1] != 24:
        raise ValueError("Unsupported H3 2D upscaler: conv_in must map 24 latent channels (coordinate channels are not supported)")
    channels = conv_in.shape[0]
    if channels % 32:
        raise ValueError("Unsupported H3 2D upscaler: hidden channels must be a multiple of 32")
    tier_dim = embed.shape[1] - 4 * FOURIER_FREQUENCIES
    if tier_dim not in (0, 32):
        raise ValueError("Unsupported H3 2D upscaler embedding width {}".format(embed.shape[1]))
    if temporal.ndim != 5 or temporal.shape[2] % 2 == 0:
        raise ValueError("Unsupported H3 2D upscaler temporal kernel {}".format(tuple(temporal.shape)))
    blocks = {}
    for stage in ("in_blocks", "out_blocks"):
        indices = sorted({int(m.group(1)) for k in sd if (m := re.match(r"resizer\.{}\.(\d+)\.".format(stage), k))})
        if not indices or indices != list(range(len(indices))):
            raise ValueError("Unsupported H3 2D upscaler: {} indices are not contiguous".format(stage))
        blocks[stage] = len(indices)
    return {"channels": channels, "embed_dim": embed.shape[0], "tier_dim": tier_dim,
            "temporal_kernel": temporal.shape[2], "in_blocks": blocks["in_blocks"], "out_blocks": blocks["out_blocks"]}


class ResBlockEmb(nn.Module):
    def __init__(self, channels, emb_channels, ops, dtype=None, device=None):
        super().__init__()
        kw = {"dtype": dtype, "device": device}
        self.in_layers = nn.Sequential(ops.GroupNorm(32, channels, **kw), nn.SiLU(), ops.Conv2d(channels, channels, 3, padding=1, **kw))
        self.emb_layers = nn.Sequential(nn.SiLU(), ops.Linear(emb_channels, 2 * channels, **kw))
        self.out_norm = ops.GroupNorm(32, channels, **kw)
        self.out_layers = nn.Sequential(nn.SiLU(), nn.Identity(), ops.Conv2d(channels, channels, 3, padding=1, **kw))

    def forward(self, x, emb):
        h = self.in_layers(x)
        scale, shift = self.emb_layers(emb).to(h.dtype)[..., None, None].chunk(2, dim=1)
        h = self.out_norm(h) * (1 + scale) + shift
        return x + self.out_layers(h)


class TemporalConv(nn.Module):
    """Per-frame GroupNorm, SiLU, depthwise temporal conv and pointwise conv, residual."""

    def __init__(self, channels, kernel, ops, dtype=None, device=None):
        super().__init__()
        kw = {"dtype": dtype, "device": device}
        self.norm = ops.GroupNorm(32, channels, **kw)
        self.dwconv = ops.Conv3d(channels, channels, (kernel, 1, 1), padding=(kernel // 2, 0, 0), groups=channels, **kw)
        self.pwconv = ops.Conv3d(channels, channels, 1, **kw)

    def forward(self, frames, b, t):
        # frames: [B*T, C, H, W]
        h = F.silu(self.norm(frames))
        h = h.unflatten(0, (b, t)).transpose(1, 2)
        h = self.pwconv(self.dwconv(h))
        return frames + h.transpose(1, 2).flatten(0, 1)


class Resizer(nn.Module):
    def __init__(self, channels, embed_dim, tier_dim, in_blocks, out_blocks, ops, dtype=None, device=None):
        super().__init__()
        kw = {"dtype": dtype, "device": device}
        self.embed = nn.Module()
        self.embed.linear = nn.Sequential(ops.Linear(4 * FOURIER_FREQUENCIES + tier_dim, embed_dim, **kw), nn.SiLU(),
                                          ops.Linear(embed_dim, embed_dim, **kw))
        self.conv_in = ops.Conv2d(24, channels, 3, padding=1, **kw)
        self.in_blocks = nn.ModuleList(ResBlockEmb(channels, embed_dim, ops, **kw) for _ in range(in_blocks))
        self.out_blocks = nn.ModuleList(ResBlockEmb(channels, embed_dim, ops, **kw) for _ in range(out_blocks))
        self.norm_out = ops.GroupNorm(32, channels, **kw)
        self.conv_out = ops.Conv2d(channels, 24, 3, padding=1, **kw)


def fourier_features(values):
    """Upstream encoding: fp32 sin/cos of value * 2**k, k < 16, without pi."""
    freqs = 2.0 ** torch.arange(FOURIER_FREQUENCIES, dtype=torch.float32)
    phases = torch.tensor(values, dtype=torch.float32)[:, None] * freqs
    return torch.cat([torch.cat([p.sin(), p.cos()]) for p in phases])[None]


class MiniMaxH3LatentUpscaler2D(nn.Module):
    """Normalized H3 video latent [B, 24, T, H, W] -> the same at (T, H', W'), one forward per frame batch."""

    def __init__(self, channels=640, embed_dim=128, tier_dim=32, temporal_kernel=5, in_blocks=12, out_blocks=12,
                 sharpness=1, chunk_frames=0, dtype=None, device=None, operations=None):
        super().__init__()
        if operations is None:
            import comfy.ops
            operations = comfy.ops.disable_weight_init
        self.dtype = dtype
        self.tier_dim = tier_dim
        self.sharpness = int(sharpness)
        self.chunk_frames = int(chunk_frames)
        self.resizer = Resizer(channels, embed_dim, tier_dim, in_blocks, out_blocks, operations, dtype=dtype, device=device)
        self.temporal_blocks = nn.ModuleList(TemporalConv(channels, temporal_kernel, operations, dtype=dtype, device=device)
                                             for _ in range(2))

    def get_dtype(self):
        return self.dtype

    @property
    def temporal_halo(self):
        """Exact temporal receptive field in latent frames; everything else runs per frame."""
        radius = self.temporal_blocks[0].dwconv.kernel_size[0] // 2
        return radius * sum((len(s) + TEMPORAL_EVERY - 1) // TEMPORAL_EVERY
                            for s in (self.resizer.in_blocks, self.resizer.out_blocks))

    def chunks(self, t):
        """(out_start, out_end, in_start, in_end) slabs; one slab covering the clip when chunking is off."""
        if self.chunk_frames <= 0 or t <= self.chunk_frames:
            return [(0, t, 0, t)]
        halo = self.temporal_halo
        return [(t0, min(t0 + self.chunk_frames, t), max(t0 - halo, 0), min(t0 + self.chunk_frames + halo, t))
                for t0 in range(0, t, self.chunk_frames)]

    def memory_required(self, shape, size):
        # about four activations of the largest stage for the frames of one slab
        n, _, t, h, w = shape
        frames = max(b - a for _, _, a, b in self.chunks(t))
        channels = self.resizer.conv_in.out_channels
        return n * frames * channels * max(h * w, size[1] * size[2]) * 4 * self.dtype.itemsize

    def embedding(self, scale_h, scale_w, device, dtype):
        # on the activations' device: offloaded comfy.ops weights stay elsewhere and are cast per call
        values = [scale_h, scale_w] + ([self.sharpness - 1] if self.tier_dim else [])
        return self.resizer.embed.linear(fourier_features(values).to(device=device, dtype=dtype))

    def _forward_frames(self, x, size, emb):
        b, _, t, h, w = x.shape
        out = self.resizer.conv_in(x.transpose(1, 2).flatten(0, 1))
        emb = emb.expand(b * t, -1)
        for stage, temporal in ((self.resizer.in_blocks, self.temporal_blocks[0]),
                                (self.resizer.out_blocks, self.temporal_blocks[1])):
            if stage is self.resizer.out_blocks:
                out = F.interpolate(out, size=size, mode="bilinear", align_corners=False)
            for i, block in enumerate(stage):
                out = block(out, emb)
                if i % TEMPORAL_EVERY == 0:
                    out = temporal(out, b, t)
        out = self.resizer.conv_out(F.silu(self.resizer.norm_out(out)))
        return out.unflatten(0, (b, t)).transpose(1, 2)

    def forward(self, x, size):
        from comfy.ldm.minimax.vae import LATENTS_MEAN, LATENTS_STD
        size = tuple(size[-2:])
        h, w = x.shape[-2:]
        if size[0] < h or size[1] < w:
            raise ValueError("The H3 2D latent upscaler only enlarges: {}x{} -> {}x{} latent".format(w, h, size[1], size[0]))
        mean = torch.tensor(LATENTS_MEAN, device=x.device, dtype=x.dtype).view(1, -1, 1, 1, 1)
        std = torch.tensor(LATENTS_STD, device=x.device, dtype=x.dtype).view(1, -1, 1, 1, 1)
        # trained on VAE latents normalized a second time with the same stats
        x = (x - mean) / std
        emb = self.embedding(size[0] / h, size[1] / w, x.device, x.dtype)
        t = x.shape[2]
        out = torch.empty(x.shape[:3] + size, device=x.device, dtype=x.dtype)
        for t0, t1, a, b in self.chunks(t):
            out[:, :, t0:t1] = self._forward_frames(x[:, :, a:b], size, emb)[:, :, t0 - a:t1 - a]
        return torch.addcmul(mean, out, std)


DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


def _resolve_dtype(name):
    import comfy.model_management
    if name == "auto":
        return comfy.model_management.vae_dtype(allowed_dtypes=[torch.float16, torch.bfloat16, torch.float32])
    return DTYPES[name]


def file_sha256(path, chunk=1 << 23):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


class TorchOps:
    """Plain PyTorch layers, for the reference layout the checkpoint must match."""
    GroupNorm = nn.GroupNorm
    Conv2d = nn.Conv2d
    Conv3d = nn.Conv3d
    Linear = nn.Linear


def expected_keys(config):
    # comfy.ops layers can create their weights lazily at load, so their state_dict is not the layout
    with torch.device("meta"):
        return MiniMaxH3LatentUpscaler2D(**config, operations=TorchOps).state_dict().keys()


def build_model(sd, sharpness=1, chunk_frames=0, dtype=torch.float32, patcher=True, operations=None):
    """A validated 2D upscaler, wrapped in a CoreModelPatcher unless patcher is False."""
    import comfy.model_management
    import comfy.model_patcher
    import comfy.ops
    config = detect_config(sd)
    if not config["tier_dim"] and sharpness != 1:
        raise ValueError("This 2D upscaler checkpoint has no sharpness tiers; use sharpness 1")
    expected = expected_keys(config)
    missing, unexpected = sorted(expected - sd.keys()), sorted(sd.keys() - expected)
    if missing or unexpected:
        raise ValueError("Unsupported H3 2D upscaler layout: missing {} unexpected {}".format(missing[:4], unexpected[:4]))
    model = MiniMaxH3LatentUpscaler2D(**config, sharpness=sharpness, chunk_frames=chunk_frames, dtype=dtype,
                                      operations=operations or comfy.ops.disable_weight_init)
    if not patcher:
        model.load_state_dict(sd, strict=True)
        return model.eval()
    comfy.model_management.archive_model_dtypes(model)
    model_patcher = comfy.model_patcher.CoreModelPatcher(model, load_device=comfy.model_management.get_torch_device(),
                                                         offload_device=comfy.model_management.unet_offload_device())
    model.load_state_dict(sd, strict=True, assign=model_patcher.is_dynamic())
    return model_patcher


def checkpoint_keys(path):
    if path.lower().endswith((".safetensors", ".sft")):
        import safetensors
        with safetensors.safe_open(path, framework="pt", device="cpu") as fh:
            return set(fh.keys())
    import comfy.utils
    return set(comfy.utils.load_torch_file(path, safe_load=True))


def is_3d_checkpoint(path):
    """The layout ComfyUI's Load Latent Upscale Model builds as MiniMaxH3LatentUpscaler."""
    keys = checkpoint_keys(path)
    return {"in_blocks.0.emb_layers.1.weight", "conv_in.weight", "in_blocks.1.dwconv.weight"} <= keys


def load_3d(model_name, path, sharpness, dtype, chunk_frames):
    """The 3D checkpoint through the core loader, unchanged; the 2D-only settings must stay at their defaults."""
    from comfy_extras.nodes_hunyuan import LatentUpscaleModelLoader
    unused = ["{} to {} (now {})".format(name, default, value)
              for name, value, default in (("sharpness", sharpness, 1), ("dtype", dtype, "auto"),
                                           ("chunk_frames", chunk_frames, 0)) if value != default]
    if unused:
        raise ValueError("{} is a 3D upscaler, which has no 2D-only settings. Set {}.".format(
            model_name, ", ".join(unused)))
    model = LatentUpscaleModelLoader.execute(model_name).result[0]
    report = "H3 3D latent upscaler (core loader) {} sha256={} dtype={}".format(
        model_name, file_sha256(path), str(model.model_dtype()).removeprefix("torch."))
    return (model, report)


class H3RegenerateUpscaleModelLoader2D:
    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths
        return {"required": {
            "model_name": (folder_paths.get_filename_list("latent_upscale_models"), {
                "tooltip": "MiniMax H3 latent upscaler. The 2D checkpoint (LBH-123-AI 2d_conv_v1) runs on this pack's port. The 3D checkpoint is loaded by ComfyUI's own loader, unchanged: it runs the whole clip in exact slabs, needs more memory and has no sharpness tiers."}),
            "sharpness": ("INT", {"default": 1, "min": 1, "max": SHARPNESS_TIERS,
                                  "tooltip": "2D only. Upstream tier: 1 stays closest to the source (softest), 6 is sharpest."}),
            "dtype": (["auto"] + list(DTYPES), {"default": "auto",
                                                 "tooltip": "2D only. Compute dtype. auto follows ComfyUI's VAE dtype choice for this device, as the 3D loader always does."}),
            "chunk_frames": ("INT", {"default": 0, "min": 0, "max": 4096,
                                     "tooltip": "2D only. Latent frames per slab, each run with its exact 24-frame temporal halo. Saves memory on long clips at extra compute; the result matches the whole-clip pass up to rounding. 0 runs the whole clip at once."}),
        }}

    RETURN_TYPES = ("LATENT_UPSCALE_MODEL", "STRING")
    RETURN_NAMES = ("upscale_model", "report")
    FUNCTION = "load"
    CATEGORY = "loaders/H3 Regenerate"
    EXPERIMENTAL = True
    DESCRIPTION = ("Loads a MiniMax H3 latent upscaler, 2D or 3D, for the core MiniMax H3 Latent Upscale With Model node. "
                   "Fixed settings; no memory-dependent behaviour.")

    def load(self, model_name, sharpness, dtype, chunk_frames):
        import comfy.utils
        import folder_paths
        path = folder_paths.get_full_path_or_raise("latent_upscale_models", model_name)
        if is_3d_checkpoint(path):
            return load_3d(model_name, path, sharpness, dtype, chunk_frames)
        sd = comfy.utils.load_torch_file(path, safe_load=True)
        resolved = _resolve_dtype(dtype)
        model = build_model(sd, sharpness=sharpness, chunk_frames=chunk_frames, dtype=resolved)
        report = "H3 2D latent upscaler {} sha256={} sharpness={} dtype={} chunk_frames={} halo={}".format(
            model_name, file_sha256(path), sharpness, str(resolved).removeprefix("torch."), chunk_frames,
            model.model.temporal_halo)
        return (model, report)
