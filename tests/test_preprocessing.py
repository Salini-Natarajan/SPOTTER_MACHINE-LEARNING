import unittest
import pandas as pd
from src.preprocessing import clean_weight
class TestWeight(unittest.TestCase):
    def test_invalid(self):
        self.assertEqual(clean_weight(pd.Series([0,-1,12])).isna().tolist(),[True,True,False])
