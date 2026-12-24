import io
import unittest
import zipfile
from unittest.mock import patch

import numpy as np

from scripts import build_data as build


class BuildTests(unittest.TestCase):
    def test_self_check(self):
        build.self_check()

    def test_feature_overlap(self):
        # Distinct indices can have the same features, even with different labels.
        x = np.array([[i // 2, float("nan")] for i in range(100)], dtype=object)
        fit, cal, test = build.split_indices(x, np.arange(100) % 2)
        seen = set(x[fit, 0])
        for split in (cal, test):
            self.assertGreater(len(split), 0)
            for key in x[split, 0]:
                self.assertNotIn(key, seen)
                seen.add(key)
        self.assertEqual(len(seen), 50)

    def test_bad_source(self):
        for row in ("1,2", "1," * 14 + "unknown"):
            archive = io.BytesIO()
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("adult.data", row)
                z.writestr("adult.test", "|1x3 Cross validator\n")
            archive.seek(0)
            with patch("urllib.request.urlopen", return_value=archive):
                with self.assertRaisesRegex(ValueError, "adult.data:1"):
                    build.load_adult()

    def test_invalid_probabilities(self):
        for scores in ([], [-0.1], [1.1], [np.nan]):
            with self.assertRaises(ValueError):
                build.rounded(np.array(scores), 1)
