"""Released node IDs, inputs, defaults and outputs change only deliberately.

After a deliberate change, regenerate tests/schema.json with H3REGENERATE_UPDATE_SCHEMA=1.
"""

import json
import os
import unittest

from common import PACK, pack

SCHEMA = PACK / "tests" / "schema.json"


def describe(cls):
    inputs = cls.INPUT_TYPES()
    return {
        "inputs": {section: {name: [spec[0] if isinstance(spec[0], str) else "COMBO",
                                    (spec[1] if len(spec) > 1 else {}).get("default")]
                             for name, spec in inputs.get(section, {}).items()}
                   for section in ("required", "optional")},
        "outputs": list(zip(cls.RETURN_TYPES, getattr(cls, "RETURN_NAMES", cls.RETURN_TYPES))),
    }


class SchemaTest(unittest.TestCase):
    def test_schema_is_unchanged(self):
        current = json.loads(json.dumps({node: describe(cls) for node, cls in pack.NODE_CLASS_MAPPINGS.items()}))
        if os.environ.get("H3REGENERATE_UPDATE_SCHEMA"):
            SCHEMA.write_text(json.dumps(current, indent=2) + "\n")
        self.assertEqual(current, json.loads(SCHEMA.read_text()))


if __name__ == "__main__":
    unittest.main()
