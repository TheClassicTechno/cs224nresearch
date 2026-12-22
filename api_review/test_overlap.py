import unittest
import overlap as o


class Overlap(unittest.TestCase):
    def test_differences(self):
        self.assertEqual(
            o.sensitivity(o.scores, o.keep),
            ([3, 3, 0], [3.12, 3.12, 6.25], [-1.39, 9.72]),
        )

    def test_invalid(self):
        with self.assertRaises(ValueError):
            o.sensitivity(o.scores * 2, o.keep)
        self.assertEqual(
            o.sensitivity([dict(x, claude=0) for x in o.scores], o.keep)[2], [0, 0]
        )
