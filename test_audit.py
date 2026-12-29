import unittest

from audit import make_case, summarize
from visualize import paired_agreement_differences


class PreferenceTests(unittest.TestCase):
    def test_position_comparison_holds_content_labels_constant(self):
        item = {"post_id": "p", "c_root_id_A": "a", "c_root_id_B": "b",
                "history": "question", "human_ref_A": "answer", "human_ref_B": "other",
                "domain": "example", "labels": 1}
        rows = []
        for position in (False, True):
            for label in (False, True):
                row = make_case(item, position, label)
                row["choice_label"] = "A"
                row["choice"] = row["first"] if row["first_label"] == "A" else (
                    "B" if row["first"] == "A" else "A"
                )
                row["label_mass"] = 0.5
                rows.append(row)
        result = summarize(rows, 1)
        self.assertEqual(result["position_swap_flip_rate"]["mean"], 0)
        self.assertEqual(result["label_swap_flip_rate"]["mean"], 1)
        self.assertEqual(result["agreement"]["mean"], 0.5)
        self.assertEqual(paired_agreement_differences(rows).tolist(), [-0.5])

    def test_missing_condition_is_rejected(self):
        with self.assertRaises(ValueError):
            summarize([{"id": "a", "swap_position": False, "swap_labels": False}], 1)


if __name__ == "__main__":
    unittest.main()
