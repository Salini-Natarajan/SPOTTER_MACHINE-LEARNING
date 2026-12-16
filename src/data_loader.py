from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
def load_data():
    return tuple(pd.read_csv(DATA / name) for name in ('train_test.csv','validation.csv','december_chart_inputs.csv','validation_predictions_template.csv'))
