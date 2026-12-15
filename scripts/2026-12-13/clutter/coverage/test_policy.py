"""Role checks use the actual release registry and do not need a GPU or a simulator."""

import unittest
import json
import os
from pathlib import Path
from check_split import check_role
from partitions import targets


class TargetRoleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(os.environ["STAGE"])
        inv = json.loads((cls.root / "assets/inventory.json").read_bytes())
        ref = json.loads((cls.root / "reports/official-objects.json").read_bytes())["records"]
        cls.excluded = {k: {r[k] for r in ref} for k in ("oid", "sha", "geom")}
        cls.train = next(r for r in inv if r["role"] == "train")
        cls.official = next(r for r in inv if r["role"] == "official")
        cls.alias = next(r for r in inv if r["role"] == "context")
        cls.internal = next(r for r in inv if r["role"] == "internal")

    def test_training_object(self):
        check_role(self.train, "train", True, self.excluded)

    def test_block_disguised_target(self):
        for key in self.excluded:
            with self.subTest(field=key):
                with self.assertRaisesRegex(ValueError, key):
                    check_role({**self.train, key: self.official[key]}, "train", True, self.excluded)

    def test_background_does_not_leak(self):
        for obj in (self.alias, self.internal, self.official):
            check_role(obj, "train", False, self.excluded)
            with self.assertRaises(ValueError):
                check_role(obj, "train", True, self.excluded)
        check_role(self.official, "test", True, self.excluded)

    def test_target_and_background_separation(self):
        s = dict(n=3, id=1, context_only=[2], targets=[0, 1])
        self.assertEqual(targets(s), [0, 1])
        with self.assertRaises(ValueError):
            targets({**s, "targets": [0, 1, 2]})


if __name__ == "__main__":
    unittest.main()
