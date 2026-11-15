import json
import unittest

from common import PACK, module

order = module("order")

TEMPLATE = PACK / "example_workflows" / "H3 Regenerate - two Ref2VA clips, refine in clip windows.json"


class WaitForSavedVideo(unittest.TestCase):
    def test_passes_the_latent_on_unchanged(self):
        samples = {"samples": object()}
        node = order.H3WaitForSavedVideo()
        self.assertIs(node.wait(samples, saved=object())[0], samples)
        self.assertIs(node.wait(samples)[0], samples)

    def test_two_clip_template_refines_only_after_the_draft_video_is_saved(self):
        graph = json.loads(TEMPLATE.read_text())
        nodes = {n["id"]: n for n in graph["nodes"]}
        links = {link[0]: link for link in graph["links"]}
        source = lambda node, name: nodes[links[next(i["link"] for i in node["inputs"] if i["name"] == name)][1]]

        wait = next(n for n in nodes.values() if n["type"] == "H3WaitForSavedVideo")
        self.assertEqual(source(wait, "saved")["title"], "Save draft")
        # every refine stage takes the draft from the wait node
        draft_users = [n for n in nodes.values() if any(i["name"] in ("draft", "joined draft") and i.get("link")
                                                        for i in n.get("inputs", []))]
        refine = [n for n in draft_users if n["title"] != "Draft video · source soundtrack"]
        self.assertEqual(len(refine), 3)
        for node in refine:
            name = "draft" if node["type"] == "H3RegeneratePlan" else "joined draft"
            self.assertIs(source(node, name), wait, node["title"])


if __name__ == "__main__":
    unittest.main()
