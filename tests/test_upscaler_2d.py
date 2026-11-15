"""Latent upscaler checks. The checkpoint tests need H3_2D_UPSCALER and
H3_3D_UPSCALER; the upstream comparison needs LBH_UPSCALER_PATH, a checkout of
LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler."""

import importlib.util
import os
import unittest

import torch

from common import module

up = module("upscaler_2d")
CHECKPOINT = os.environ.get("H3_2D_UPSCALER")
CHECKPOINT_3D = os.environ.get("H3_3D_UPSCALER")
UPSTREAM = os.environ.get("LBH_UPSCALER_PATH")


def checkpoint():
    import comfy.utils
    return comfy.utils.load_torch_file(CHECKPOINT, safe_load=True)


def tiny_state_dict(tier_dim=32):
    torch.manual_seed(0)
    model = up.MiniMaxH3LatentUpscaler2D(channels=32, embed_dim=16, tier_dim=tier_dim, in_blocks=3, out_blocks=2,
                                         dtype=torch.float32)
    return {k: torch.randn_like(v) * 0.05 for k, v in model.state_dict().items()}


class Layout(unittest.TestCase):
    def test_detects_config(self):
        cfg = up.detect_config(tiny_state_dict())
        self.assertEqual(cfg, {"channels": 32, "embed_dim": 16, "tier_dim": 32, "temporal_kernel": 5,
                               "in_blocks": 3, "out_blocks": 2})

    def test_refuses_other_checkpoints(self):
        with self.assertRaisesRegex(ValueError, "Not an H3 2D"):
            up.detect_config({"conv_in.weight": torch.zeros(512, 24, 3, 3, 3)})
        sd = tiny_state_dict()
        sd["resizer.conv_in.weight"] = torch.zeros(32, 26, 3, 3)
        with self.assertRaisesRegex(ValueError, "coordinate"):
            up.detect_config(sd)
        sd = tiny_state_dict()
        sd["resizer.extra.weight"] = torch.zeros(1)
        with self.assertRaisesRegex(ValueError, "unexpected"):
            up.build_model(sd, patcher=False)

    def test_tierless_checkpoint_refuses_sharpness(self):
        with self.assertRaisesRegex(ValueError, "no sharpness"):
            up.build_model(tiny_state_dict(tier_dim=0), sharpness=3, patcher=False)

    def test_halo_is_the_temporal_receptive_field(self):
        model = up.build_model(tiny_state_dict(), patcher=False)
        self.assertEqual(model.temporal_halo, 2 * (2 + 1))  # ceil(3/2) + ceil(2/2) temporal convs, radius 2

    def test_chunked_equals_whole_clip(self):
        sd = tiny_state_dict()
        whole = up.build_model(sd, patcher=False)
        chunked = up.build_model(sd, chunk_frames=4, patcher=False)
        x = torch.randn(1, 24, 17, 3, 4)
        with torch.inference_mode():
            torch.testing.assert_close(chunked(x, (17, 6, 8)), whole(x, (17, 6, 8)), rtol=1e-5, atol=1e-5)
        self.assertGreater(len(chunked.chunks(17)), 1)

    def test_layers_with_weights_created_at_load(self):
        # comfy.ops Linear creates its weights at load under dynamic VRAM, so its state_dict starts without them
        class LazyLinear(torch.nn.Module):
            def __init__(self, in_features, out_features, bias=True, dtype=None, device=None):
                super().__init__()
                self.weight = self.bias = None

            def _load_from_state_dict(self, state_dict, prefix, *args):
                self.weight = torch.nn.Parameter(state_dict[prefix + "weight"].clone())
                self.bias = torch.nn.Parameter(state_dict[prefix + "bias"].clone())

            def forward(self, x):
                return torch.nn.functional.linear(x, self.weight, self.bias)

        class LazyOps(up.TorchOps):
            Linear = LazyLinear

        sd = tiny_state_dict()
        lazy = up.build_model(sd, patcher=False, operations=LazyOps)
        plain = up.build_model(sd, patcher=False)
        x = torch.randn(1, 24, 3, 3, 4)
        with torch.inference_mode():
            torch.testing.assert_close(lazy(x, (3, 6, 8)), plain(x, (3, 6, 8)))

    def test_weights_offloaded_from_the_compute_device(self):
        # dynamic VRAM keeps comfy.ops weights off the compute device and casts them per call;
        # meta activations with CPU weights catch any tensor still made on the weights' device
        import comfy.ops
        model = up.build_model(tiny_state_dict(), patcher=False, operations=comfy.ops.manual_cast)
        x = torch.randn(1, 24, 3, 3, 4, device="meta")
        with torch.inference_mode():
            out = model(x, (3, 6, 8))
        self.assertEqual((out.device.type, tuple(out.shape)), ("meta", (1, 24, 3, 6, 8)))

    def test_refuses_downscaling(self):
        model = up.build_model(tiny_state_dict(), patcher=False)
        with self.assertRaisesRegex(ValueError, "only enlarges"):
            model(torch.randn(1, 24, 2, 4, 4), (2, 2, 4))


@unittest.skipUnless(CHECKPOINT, "set H3_2D_UPSCALER to the 2d_conv_v1 checkpoint")
class RealCheckpoint(unittest.TestCase):
    def test_native_upscale_node_runs_it_and_keeps_audio(self):
        from comfy.nested_tensor import NestedTensor
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3LatentUpscaleWithModel
        patcher = up.build_model(checkpoint(), dtype=torch.float32)
        video, audio = torch.randn(1, 24, 2, 4, 6), torch.randn(1, 32, 2, 5)
        latent = {"samples": NestedTensor((video, audio)), "noise_mask": torch.ones(1)}
        out = MiniMaxH3LatentUpscaleWithModel.execute(patcher, latent, 192, 128)[0]
        upscaled, kept = out["samples"].tensors
        self.assertEqual(tuple(upscaled.shape), (1, 24, 2, 8, 12))
        self.assertIs(kept, audio)
        self.assertNotIn("noise_mask", out)
        self.assertTrue(torch.isfinite(upscaled).all())



class LoaderNode(unittest.TestCase):
    """The loader node on real checkpoints, both 2D and 3D, through the core upscale node."""

    def node_load(self, path, **settings):
        import folder_paths
        folder_paths.add_model_folder_path("latent_upscale_models", os.path.dirname(path))
        args = dict(sharpness=1, dtype="auto", chunk_frames=0)
        args.update(settings)
        return up.H3RegenerateUpscaleModelLoader2D().load(os.path.basename(path), **args)

    def upscale(self, model):
        from comfy.nested_tensor import NestedTensor
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3LatentUpscaleWithModel
        torch.manual_seed(3)
        video, audio = torch.randn(1, 24, 7, 4, 6), torch.randn(1, 32, 2, 12)
        out = MiniMaxH3LatentUpscaleWithModel.execute(model, {"samples": NestedTensor((video, audio))}, 192, 128)[0]
        upscaled, kept = out["samples"].tensors
        self.assertEqual(tuple(upscaled.shape), (1, 24, 7, 8, 12))
        self.assertIs(kept, audio)
        self.assertTrue(torch.isfinite(upscaled).all())

    @unittest.skipUnless(CHECKPOINT, "set H3_2D_UPSCALER")
    def test_2d(self):
        model, report = self.node_load(CHECKPOINT, sharpness=2)
        self.assertIn("2D latent upscaler", report)
        self.upscale(model)

    @unittest.skipUnless(CHECKPOINT_3D, "set H3_3D_UPSCALER to the 3d_conv_v1 checkpoint")
    def test_3d_goes_to_the_core_loader(self):
        from comfy.ldm.minimax.latent_upscaler import MiniMaxH3LatentUpscaler
        model, report = self.node_load(CHECKPOINT_3D)
        self.assertIsInstance(model.model, MiniMaxH3LatentUpscaler)
        self.assertIn("3D latent upscaler (core loader)", report)
        self.upscale(model)

    @unittest.skipUnless(CHECKPOINT_3D, "set H3_3D_UPSCALER to the 3d_conv_v1 checkpoint")
    def test_3d_refuses_2d_only_settings(self):
        for setting, fix in ((dict(sharpness=3), "sharpness to 1 \\(now 3\\)"),
                             (dict(dtype="fp16"), "dtype to auto \\(now fp16\\)"),
                             (dict(chunk_frames=8), "chunk_frames to 0 \\(now 8\\)")):
            with self.assertRaisesRegex(ValueError, "is a 3D upscaler.*Set " + fix):
                self.node_load(CHECKPOINT_3D, **setting)

@unittest.skipUnless(UPSTREAM, "set LBH_UPSCALER_PATH to compare against the upstream implementation")
class MatchesUpstream(unittest.TestCase):
    """Our 2D port against LBH-123-AI's own implementation, on the same weights."""

    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("lbh_upscaler_2d", os.path.join(UPSTREAM, "nodes", "minimax_h3_latent_upscaler_2d.py"))
        cls.lbh = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.lbh)

    def compare(self, sd, frames, size_in, size_out):
        sd32 = {k: v.float() for k, v in sd.items()}
        cfg = up.detect_config(sd32)
        reference = self.lbh.VideoLatentResizer(
            in_channels=24, in_blocks=cfg["in_blocks"], out_blocks=cfg["out_blocks"], channels=cfg["channels"],
            dropout=0.0, temporal_every=2, use_multiscale_temporal=False, temporal_kernel=cfg["temporal_kernel"],
            use_dual_scale=True, use_coord=False, use_se=False, use_large_kernel=False, use_post_refine=False,
            embed_dim=cfg["embed_dim"], tier_dim=cfg["tier_dim"])
        reference.load_state_dict(sd32, strict=True)
        reference.eval()
        torch.manual_seed(2)
        x = torch.randn((1, 24, frames) + size_in)
        mean, std = self.lbh._make_norm_tensors(x.device, x.dtype)
        for sharpness in (1, 4):
            ours = up.build_model(sd32, sharpness=sharpness, patcher=False)
            with torch.inference_mode():
                expected = reference._forward_full((x - mean) / std, size_out, tier=sharpness) * std + mean
                actual = ours(x, (frames,) + size_out)
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)

    def test_random_weights(self):
        # 2.5x / 2.33x, a non-integer target like 768x1152 -> 1440x2176
        self.compare(tiny_state_dict(), 6, (4, 6), (10, 14))

    @unittest.skipUnless(CHECKPOINT, "set H3_2D_UPSCALER to the 2d_conv_v1 checkpoint")
    def test_real_checkpoint(self):
        self.compare(checkpoint(), 6, (4, 6), (10, 14))

if __name__ == "__main__":
    unittest.main()
