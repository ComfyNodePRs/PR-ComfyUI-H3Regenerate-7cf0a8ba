import json
import os
import tempfile
import unittest

import torch

from common import module

lora = module("lora")
plan = module("plan")
tiles = module("tiles")
av_latent = module("av_latent")
LORA = os.environ.get("H3_REFINER_LORA")


def av(t=42, h=90, w=136, audio_t=235, value=None):
    from comfy.nested_tensor import NestedTensor
    torch.manual_seed(0)
    return {"samples": NestedTensor((torch.randn(1, 24, t, h, w), torch.randn(1, 32, 2, audio_t)))}


def patcher():
    import comfy.model_patcher
    return comfy.model_patcher.ModelPatcher(torch.nn.Linear(1, 1), torch.device("cpu"), torch.device("cpu"))


class FakeH3:
    """Just enough of a BaseModel for LoRA key mapping: the full H3 state dict on the meta device."""

    def __init__(self):
        import comfy.ops
        from comfy.ldm.minimax.model import MiniMaxH3Model
        with torch.device("meta"):
            dm = MiniMaxH3Model(dtype=torch.bfloat16, device="meta", operations=comfy.ops.disable_weight_init)
        self.sd = {"diffusion_model." + k: v for k, v in dm.state_dict().items()}
        self.model_config = type("Config", (), {"unet_config": {}})()

    def state_dict(self):
        return self.sd


class StrictLora(unittest.TestCase):
    def test_layers_and_unknown_keys(self):
        sd = {"diffusion_model.a.lora_A.weight": 0, "diffusion_model.a.lora_B.weight": 0, "diffusion_model.b.alpha": 0}
        self.assertEqual(lora.lora_layers(sd), ["diffusion_model.a", "diffusion_model.b"])
        with self.assertRaisesRegex(ValueError, "Unrecognized"):
            lora.lora_layers({"diffusion_model.a.weird": 0})

    def test_refuses_diffusers_and_unmatched_layers(self):
        model = type("P", (), {"model": FakeH3()})()
        with self.assertRaisesRegex(ValueError, "Diffusers"):
            lora.strict_patches(model, {"transformer.blocks.0.attn.lora_A.weight": torch.zeros(1, 1),
                                        "transformer.blocks.0.attn.lora_B.weight": torch.zeros(1, 1)})
        with self.assertRaisesRegex(ValueError, "1 of 2 LoRA layers"):
            lora.strict_patches(model, {
                "diffusion_model.blocks.0.attn.out_proj.lora_A.weight": torch.zeros(1, 7168),
                "diffusion_model.blocks.0.attn.out_proj.lora_B.weight": torch.zeros(5376, 1),
                "diffusion_model.blocks.99.nothing.lora_A.weight": torch.zeros(1, 1),
                "diffusion_model.blocks.99.nothing.lora_B.weight": torch.zeros(1, 1)})

    @unittest.skipUnless(LORA, "set H3_REFINER_LORA to the converted Open-H3-Regenerate-2K LoRA")
    def test_converted_refiner_lora_patches_every_layer(self):
        import comfy.utils
        sd = comfy.utils.load_torch_file(LORA, safe_load=True)
        patches = lora.strict_patches(type("P", (), {"model": FakeH3()})(), sd)
        self.assertEqual(len(patches), len(lora.lora_layers(sd)))
        self.assertEqual(len(patches), 258)


class PlanReport(unittest.TestCase):
    def context_windows(self, model, length=124, overlap=39):
        from comfy_extras.nodes_context_windows import MiniMaxH3ContextWindowsNode
        return MiniMaxH3ContextWindowsNode.execute(model, length, overlap, "pyramid", True)[0]

    def test_untiled_single_window(self):
        report = plan.resolve_plan(patcher(), av(), steps=3)
        self.assertEqual(report["frames"], 141)
        self.assertEqual(report["size"], [2176, 1440])
        self.assertEqual(report["windows"], [{"tokens": [0, 42], "frames": [0, 141], "audio": [0, 235], "phase_aligned": True}])
        self.assertEqual(report["forwards"], 3)

    def test_core_context_windows_and_tiles(self):
        model = tiles.apply_tiles(self.context_windows(patcher()), tiles.validate_spec(1152, 800, 128))
        report = plan.resolve_plan(model, av(), steps=3)
        # 124 frames = 37 tokens, 39 frames overlap = 12 tokens: [0,37) then flush [5,42)
        self.assertEqual([w["tokens"] for w in report["windows"]], [[0, 37], [5, 42]])
        self.assertTrue(all(w["phase_aligned"] for w in report["windows"]))
        self.assertEqual(report["windows"][1]["frames"], [17, 141])
        self.assertEqual(report["temporal"]["schedule"], "standard_static")
        self.assertEqual(len(report["tiles"]), 4)
        self.assertEqual(report["tiles"][-1], {"x": 1024, "y": 640, "width": 1152, "height": 800})
        self.assertEqual(report["forwards"], 3 * 2 * 4)
        self.assertIn("2 window(s) x 4 tile(s)", plan.summary(report))

    def test_hash_is_stable_and_follows_geometry(self):
        a = plan.resolve_plan(tiles.apply_tiles(patcher(), tiles.validate_spec(1152, 800, 128)), av())
        b = plan.resolve_plan(tiles.apply_tiles(patcher(), tiles.validate_spec(1152, 800, 128)), av())
        c = plan.resolve_plan(tiles.apply_tiles(patcher(), tiles.validate_spec(1152, 800, 96)), av())
        self.assertEqual(a["plan_sha256"], b["plan_sha256"])
        self.assertNotEqual(a["plan_sha256"], c["plan_sha256"])

    def test_retiling_replaces_earlier_tiles(self):
        import comfy.patcher_extension
        model = tiles.apply_tiles(tiles.apply_tiles(patcher(), tiles.validate_spec(1152, 800, 128)),
                                  tiles.validate_spec(0, 0, 0))
        wrappers = model.get_wrappers(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, tiles.WRAPPER_KEY)
        self.assertEqual(len(wrappers), 1)
        self.assertEqual(len(plan.resolve_plan(model, av())["tiles"]), 1)

    def test_step_dependent_schedule_is_refused(self):
        from comfy_extras.nodes_context_windows import ContextWindowsManualNode
        model = ContextWindowsManualNode.execute(patcher(), 20, 5, "standard_uniform", 1, False, "pyramid", 2, False)[0]
        with self.assertRaisesRegex(ValueError, "changes with the step"):
            plan.resolve_plan(model, av())


class AVLatentCheckpoint(unittest.TestCase):
    def test_round_trip_is_lossless_and_tamper_checked(self):
        import safetensors.torch
        latent = av(t=7, h=6, w=8, audio_t=11)
        latent["samples"] = type(latent["samples"])((latent["samples"].tensors[0].to(torch.bfloat16),
                                                     latent["samples"].tensors[1]))
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "x" + av_latent.SUFFIX)
            manifest = av_latent.save_av_latent(path, latent, {"prompt": "{}"})
            loaded, check = av_latent.load_av_latent(path)
            self.assertEqual(manifest, check)
            for a, b in zip(latent["samples"].tensors, loaded["samples"].tensors):
                self.assertEqual(a.dtype, b.dtype)
                self.assertTrue(torch.equal(a, b))
            tensors = safetensors.torch.load_file(path)
            with safetensors.safe_open(path, framework="pt") as fh:
                metadata = fh.metadata()
            tensors["audio"][0, 0, 0, 0] += 1
            safetensors.torch.save_file(tensors, path, metadata=metadata)
            with self.assertRaisesRegex(ValueError, "does not match its manifest"):
                av_latent.load_av_latent(path)

    def test_refuses_single_stream_latents(self):
        with self.assertRaisesRegex(ValueError, "two nested streams"):
            av_latent.manifest_for(*av_latent.av_streams({"samples": torch.zeros(1, 4, 8, 8)}))


class AudioPreservation(unittest.TestCase):
    """The core node chain the workflow uses: freeze the audio for sampling, then put the draft audio back."""

    def test_mask_and_swap_with_core_nodes(self):
        from comfy_extras.nodes_lt import LTXVConcatAVLatent, LTXVSeparateAVLatent
        from nodes import SetLatentNoiseMask
        draft = av(t=7, h=6, w=8, audio_t=11)
        video_latent, audio_latent = LTXVSeparateAVLatent.execute(draft)
        frozen = SetLatentNoiseMask().set_mask(audio_latent, torch.zeros(1, 1, 1))[0]
        masked = LTXVConcatAVLatent.execute(draft, frozen)[0]
        video_mask, audio_mask = masked["noise_mask"].tensors
        self.assertTrue(bool((video_mask == 1).all()))
        self.assertEqual(float(audio_mask.max()), 0.0)
        refined = av(t=7, h=6, w=8, audio_t=11)  # stands in for the sampler output
        final = LTXVConcatAVLatent.execute(refined, audio_latent)[0]
        self.assertIs(final["samples"].tensors[1], draft["samples"].tensors[1])
        self.assertIs(final["samples"].tensors[0], refined["samples"].tensors[0])
        self.assertNotIn("noise_mask", final)


if __name__ == "__main__":
    unittest.main()
