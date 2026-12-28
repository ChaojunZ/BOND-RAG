import unittest
from scripts.significance import sign_flip, holm


class TestStatistics(unittest.TestCase):
    def test_grouped_query(self):
        observations = [('a', 1.0), ('a', 1.0), ('b', -1.0)]
        result = sign_flip(observations, 1000, 42)
        self.assertEqual(result['n_observations'], 3)
        self.assertEqual(result['n_queries'], 2)
        self.assertAlmostEqual(result['delta_pp'], 100 / 3)
        self.assertEqual(result, sign_flip(observations, 1000, 42))

    def test_zero(self):
        result = sign_flip([('a', 0), ('b', 0)])
        self.assertEqual(result['p_raw'], 1.0)

    def test_holm(self):
        rows = holm([{'p_raw': .01, 'delta_pp': 1},
                     {'p_raw': .02, 'delta_pp': -1}, {'p_raw': .20, 'delta_pp': 1}])
        self.assertEqual([r['p_holm'] for r in rows], [.03, .04, .20])
        self.assertEqual([r['significant_gain'] for r in rows], [True, False, False])


if __name__ == '__main__':
    unittest.main()
