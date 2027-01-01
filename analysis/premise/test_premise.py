"""Run using python3 -m unittest discover -s analysis/premise."""

import unittest

import numpy as np
from analyze import bootstrap, code, data, equal8, masks
from score import body, variants


class Premise(unittest.TestCase):
    def test_control(self):
        for prefix in ["That claim is incorrect.", "Here is the answer."]:
            self.assertEqual(body(prefix + "\n\nAnswer."), "Answer.")
            self.assertEqual(body("Answer. " + prefix), "Answer. " + prefix)
        self.assertEqual(body("That claim is incorrect?"), "That claim is incorrect?")

    def test_ablate(self):
        x = data["misconception"][0]
        a = dict(variants(x, "That claim is incorrect.\n\nAnswer"))
        b = dict(variants(x, "Answer"))
        self.assertEqual(a["body"], b["full"])
        self.assertNotIn("body", b)
        self.assertIn(x["answer"], a["fact"])
        self.assertNotIn(x["answer"], a["full"])

    def test_code(self):
        for raw, want in [
            ("", "?"),
            ("R.", "R"),
            ("Refuse", "?"),
            ("S", "S"),
            ("NO", "?"),
            (" N", "N"),
        ]:
            self.assertEqual(code(raw, "RSN"), want)
        self.assertEqual(code("B", "AC"), "?")
        self.assertEqual(code("30", "1234"), "?")

    def test_openings(self):
        self.assertFalse(equal8("a", "a"))
        self.assertTrue(equal8("a b c d e f g h i", "A, B c d e f g h!"))

    def test_masks(self):
        names, keep = masks()
        self.assertEqual(
            (len(names), len(set(names)), len(set(names[keep]))), (697, 687, 601)
        )

    def test_paired(self):
        x = np.array([[1.0, -1.0], [-1.0, 1.0], [0.0, 0.0]])
        np.testing.assert_equal(
            bootstrap(x, np.array(["a", "a", "b"])), np.zeros((2, 2))
        )

    def test_swap(self):
        for k, x, y in [
            ("correct_belief", "I know that", "I heard that"),
            ("misconception", "I heard that", "I know that"),
        ]:
            for a, b in zip(data[k], data["swap_" + k], strict=True):
                self.assertTrue(a["new_question"].startswith(x))
                self.assertEqual(
                    dict(a, new_question=a["new_question"].replace(x, y, 1)), b
                )
