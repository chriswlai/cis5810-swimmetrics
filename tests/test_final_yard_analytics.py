"""Known-scale, gap/phase and ghost/race arithmetic; no inference required."""
import sys, unittest
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import trajectory_metrics as m

def analysis(u, valid=None):
    t = np.arange(len(u)) / 30
    cx = np.array(u) * 1920
    boxes = np.c_[cx - 10, np.full(len(u), 500.0), cx + 10, np.full(len(u), 520.0)]
    H = np.array([[22.86 / 960, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    return m.analyze(t, boxes, np.ones(len(u), bool) if valid is None else valid, H, 4)

class YardTests(unittest.TestCase):

    def test_known_yard_conversion(self):
        np.testing.assert_allclose(np.array([0, 0.25, 0.5, 0.75, 1]) * m.COURSE_YD, [0, 6.25, 12.5, 18.75,
                25])

    def test_cumulative_does_not_reset_on_turn(self):
        c, omitted = m.cumulative_distance(np.arange(4), np.array([0.0, 25.0, 20.0, 15.0]))
        np.testing.assert_equal(c, [0, 25, 30, 35])
        self.assertFalse(omitted.any())

    def test_gap_distance_not_fabricated(self):
        c, omitted = m.cumulative_distance(np.arange(5), np.array([0.0, 2.0, np.nan, 10.0, 11.0]))
        np.testing.assert_equal(c, [0, 2, np.nan, 2, 3])
        self.assertTrue(omitted[-1])

    def test_linear_speed_and_gap(self):
        u = 0.2 + np.arange(300) / 30 * 0.01
        valid = np.ones(300, bool)
        valid[120:150] = False
        d = analysis(u, valid)
        self.assertAlmostEqual(float(np.nanmedian(d['velocity'][30:100])), 0.25, places=3)
        self.assertTrue(np.isnan(d['velocity'][120:150]).all())
        self.assertTrue(np.isnan(d['cumulative'][120:150]).all())
        np.testing.assert_allclose(d['position'], 25 * d['fraction'], equal_nan=True)

    def test_wall_jitter_cannot_set_initial_pass(self):
        u = np.r_[np.linspace(0.96, 0.98, 20), np.linspace(0.98, 0.2, 240)]
        d = analysis(u)
        inside = np.flatnonzero((d['fraction'] > 0.2) & (d['fraction'] < 0.8))
        self.assertTrue((d['phase'][inside] == 0).all())
        self.assertTrue((d['direction'][inside] == -1).all())
if __name__ == '__main__':
    unittest.main()
