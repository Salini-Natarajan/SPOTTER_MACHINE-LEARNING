import unittest
import pandas as pd
from src.feature_engineering import features
class TestFeatures(unittest.TestCase):
    def test_route(self):
        f=features(pd.DataFrame(dict(pickup=['A'],delivery=['B'],equipment=['Dry Van'],distance=[100],weight=[1000],date=['2025-12-01'])),False)
        self.assertEqual(f.route.iloc[0],'A|B')
        self.assertAlmostEqual(f.inv_distance.iloc[0],.01)
