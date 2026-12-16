import unittest
import pandas as pd
from src.data_loader import ROOT
from score import validate_predictions, validate_december
class TestPredictions(unittest.TestCase):
    def test_submission(self):
        validate_predictions(pd.read_csv(ROOT/'validation_predictions.csv'))
    def test_december(self):
        validate_december(pd.read_csv(ROOT/'december_predictions.csv'))
