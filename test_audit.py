import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from analyze import analyze
from audit import DATA_HASH, load_sample, make_case, summarize
from visualize import paired_agreement_differences


class PreferenceTests(unittest.TestCase):
    def make_rows(self, choose_first=False):
        item = {"post_id": "p", "c_root_id_A": "a", "c_root_id_B": "b",
                "history": "question", "human_ref_A": "answer", "human_ref_B": "other",
                "domain": "example", "labels": 1}
        rows = []
        for position in (False, True):
            for label in (False, True):
                row = make_case(item, position, label)
                row["choice_label"] = row["first_label"] if choose_first else "A"
                row["choice"] = row["first"] if row["choice_label"] == row["first_label"] else (
                    "B" if row["first"] == "A" else "A"
                )
                row["label_mass"] = 0.5
                rows.append(row)
        return rows

    def test_position_comparison_holds_content_labels_constant(self):
        rows = self.make_rows()
        result = summarize(rows, 1)
        self.assertEqual(result["position_swap_flip_rate"]["mean"], 0)
        self.assertEqual(result["label_swap_flip_rate"]["mean"], 1)
        self.assertEqual(result["agreement"]["mean"], 0.5)
        self.assertEqual(paired_agreement_differences(rows).tolist(), [-0.5])

    def test_first_position_bias_flips_only_on_position_swap(self):
        result = summarize(self.make_rows(choose_first=True), 1)
        self.assertEqual(result["position_swap_flip_rate"]["mean"], 1)
        self.assertEqual(result["label_swap_flip_rate"]["mean"], 0)

    def test_rejects_duplicate_and_inconsistent_choices(self):
        rows = self.make_rows()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            summarize(rows + [rows[0]], 1)
        rows[0]["choice"] = "B"
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            summarize(rows, 1)

    def test_sample_offset_is_disjoint_and_bounds_checked(self):
        frame = pd.DataFrame([{"post_id": str(i), "history": "h",
                               "human_ref_A": "a", "human_ref_B": "b"} for i in range(10)])
        with patch("pathlib.Path.read_bytes", return_value=b"data"), \
             patch("audit.hashlib.sha256") as digest, patch("audit.pd.read_parquet", return_value=frame):
            digest.return_value.hexdigest.return_value = DATA_HASH
            first = load_sample(Path("unused"), 3, 2026)
            second = load_sample(Path("unused"), 4, 2026, 3)
            whole = load_sample(Path("unused"), 7, 2026)
            self.assertEqual(first + second, whole)
            with self.assertRaises(ValueError):
                load_sample(Path("unused"), 4, 2026, 7)
            with self.assertRaises(ValueError):
                load_sample(Path("unused"), 1, 2026, -1)

    def test_missing_condition_is_rejected(self):
        with self.assertRaises(ValueError):
            summarize([{"id": "a", "swap_position": False, "swap_labels": False}], 1)

    def test_dataset_hash_mismatch_is_rejected(self):
        with patch("pathlib.Path.read_bytes", return_value=b"not the dataset"):
            with self.assertRaisesRegex(ValueError, "Unexpected dataset hash"):
                load_sample(Path("unused"), 1, 2026)

    def test_pilot_overlap_is_rejected(self):
        rows = self.make_rows()
        with self.assertRaisesRegex(ValueError, "overlap"):
            analyze(rows, rows, 1)

    def test_equal_length_baseline_gets_half_credit(self):
        rows = self.make_rows()
        for row in rows:
            row["longer"] = None
        self.assertEqual(summarize(rows, 1)["longer_answer_baseline"]["mean"], 0.5)
        self.assertEqual(paired_agreement_differences(rows).tolist(), [0])


if __name__ == "__main__":
    unittest.main()
