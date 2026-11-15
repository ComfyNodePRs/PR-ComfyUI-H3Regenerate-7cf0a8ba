import unittest

import torch

from common import module

clips = module("clips")
planner = module("planner")
plan_module = module("plan")


def patcher():
    import comfy.model_patcher
    return comfy.model_patcher.ModelPatcher(torch.nn.Linear(1, 1), torch.device("cpu"), torch.device("cpu"))


def draft(t, w=640, h=640, audio_t=1142):
    from comfy.nested_tensor import NestedTensor
    return {"samples": NestedTensor((torch.zeros(1, 24, t, h // 16, w // 16), torch.zeros(1, 32, 2, audio_t)))}


def two_clips():
    node = clips.H3RegenerateClipWindows()
    first = node.add(345, 39)[0]
    return node.add(340, 39, first)[0]


class ClipWindows(unittest.TestCase):
    def test_token_and_frame_grid(self):
        self.assertEqual([clips.latent_tokens(f) for f in (5, 39, 124, 345, 340)], [2, 12, 37, 102, 100])
        self.assertEqual([clips.frame_start(t) for t in (0, 1, 2, 5, 90, 102, 202)], [0, 1, 5, 17, 306, 345, 685])

    def test_two_clip_draft(self):
        # clip 1: frames 0-345; clip 2: its 39 hidden frames from 306, then 340 new to 685
        self.assertEqual(two_clips(), [(0, 102), (90, 202)])

    def test_three_clips_chain(self):
        node = clips.H3RegenerateClipWindows()
        w = node.add(124, 39)[0]
        w = node.add(119, 39, w)[0]
        w = node.add(119, 22, w)[0]
        self.assertEqual(w, [(0, 37), (25, 72), (65, 107)])
        clips.check_windows(w, 107)

    def test_invalid_lengths(self):
        with self.assertRaisesRegex(ValueError, "17n \\+ 5"):
            clips.add_clip(None, 340, 39)
        with self.assertRaisesRegex(ValueError, "multiple of 17"):
            clips.add_clip([(0, 102)], 345, 39)
        with self.assertRaisesRegex(ValueError, "hidden overlap"):
            clips.add_clip([(0, 102)], 340, 40)
        with self.assertRaisesRegex(ValueError, "does not fit"):
            clips.add_clip([(0, 12)], 340, 39)

    def test_draft_length_must_match(self):
        with self.assertRaisesRegex(ValueError, "the draft has 200"):
            clips.check_windows(two_clips(), 200)

    def test_each_window_keeps_its_own_conditioning(self):
        # core gives window i conditioning int(centre * count); uneven clips can break that
        with self.assertRaisesRegex(ValueError, "Clip 2's window"):
            clips.check_windows([(0, 102), (90, 107), (102, 300)], 300)


class PlanWithClipWindows(unittest.TestCase):
    def plan(self, **overrides):
        settings = dict(seed=46652704510, target="custom", schedule="release 3 steps", strength=0.7, steps=2,
                        windows=2, window_overlap=12, fuse_method="pyramid", freenoise=True, tile_columns=2,
                        tile_rows=2, tile_overlap=128, clip_windows=two_clips(), short_edge=896)
        settings.update(overrides)
        return planner.make_plan(patcher(), draft(202), **settings)

    def test_refines_in_the_clip_windows_at_a_custom_size(self):
        model, _, width, height, report = self.plan()
        self.assertEqual((width, height), (896, 896))
        self.assertEqual([w["tokens"] for w in report["windows"]], [[0, 102], [90, 202]])
        self.assertEqual([w["frames"] for w in report["windows"]], [[0, 345], [306, 685]])
        self.assertEqual(report["temporal"]["schedule"], clips.SCHEDULE_NAME)
        self.assertTrue(report["temporal"]["split_conds_to_windows"])
        self.assertFalse(report["temporal"]["freenoise"])
        self.assertEqual([t["width"] for t in report["tiles"]], [512] * 4)
        self.assertEqual(report["short_edge"], 896)
        handler = model.model_options["context_handler"]
        self.assertEqual((handler.context_length, handler.context_overlap), (112, 12))
        # the report node accepts the clip schedule too
        self.assertEqual(plan_module.resolve_plan(model, draft(202, 896, 896))["windows"], report["windows"])

    def test_node_signature_keeps_old_positional_calls(self):
        out = planner.H3RegeneratePlan().plan(patcher(), draft(202), 1, "1080p", "release 3 steps", 0.7, 2, 2, 12,
                                              "pyramid", True, 2, 2, 128)
        self.assertEqual((out[3], out[4]), (1088, 1088))
        out = planner.H3RegeneratePlan().plan(patcher(), draft(202), 1, "custom", "release 3 steps", 0.7, 2, 2, 12,
                                              "pyramid", True, 2, 2, 128, two_clips(), 896)
        self.assertIn("2 window(s) x 4 tile(s)", out[6])

    def test_custom_short_edge_on_the_grid(self):
        self.assertEqual(planner.target_size(640, 640, "custom", 896), (896, 896))
        self.assertEqual(planner.target_size(768, 1152, "custom", 1088), (1088, 1632))
        with self.assertRaisesRegex(ValueError, "multiple of 32"):
            planner.target_size(640, 640, "custom", 900)
        with self.assertRaisesRegex(ValueError, "the draft has"):
            self.plan(clip_windows=[(0, 102), (90, 200)])


if __name__ == "__main__":
    unittest.main()
