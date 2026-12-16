# Spotter | Freight rate prediction

A chronological regression experiment predicting total posted freight rate in USD. The selected LightGBM model uses the feature schema shared by both prediction inputs; it is trained once on all 48,000 labeled loads to generate both outputs.

## Reproduce
Python 3.13 was used. Place the original supplied CSVs in `data/` with these names (rename hyphens to underscores):
- train_test.csv
- validation.csv
- validation_predictions_template.csv
- december_chart_inputs.csv

```bash
python -m pip install -r requirements.txt
python -m src.eda
python main.py
python -m unittest discover -s tests
python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
```

Raw assessment files are deliberately excluded from the repository package; use the original attachments. The provided scorer is unchanged. Generated outputs and metrics are included. Training runs the full experiment before inference; no external data or hidden labels are used.

## Method
Jan–Aug: training (38,477); September: model selection (4,670); Jan–Sep: refit (43,147); October: forward holdout (4,853). Final training: January–October (48,000). November–December labels are not available. Compare MAE (primary), RMSE, MAPE and R² on total dollars. Models predict dollars per mile and multiply by distance. Nonpositive weights become missing, with native tree handling or train-only median imputation for linear models. Route and calendar features, inverse and log distance are derived. IDs are never features. All positive target observations, including extreme rates, remain in training and evaluation. The full feature experiment includes market_index and quote_signal; the common feature experiment excludes these and coordinates because the December inputs lack them. The common-feature LightGBM achieved the lowest September MAE among tested configurations and performed better than full-feature LightGBM on October. The scorer verifies output format, not accuracy. The origin of quote_signal is undocumented, and its stability is questionable, so excluding it also reduces potential proxy leakage risk. No claim is made about true hidden-test accuracy or global optimality.

## Outputs
- `validation_predictions.csv`: 12,000 positive predictions aligned by load ID
- `december_predictions.csv`: 31 fixed-route daily predictions
- `scorer_results/candidate_december.png`: official chart
- `results/metrics.json`: measured model results
- `reports/report.pdf`: technical assessment report

Limitations: only ten months of history, eight unseen pickup cities in validation, annual seasonality not established, extreme targets dominate RMSE, no exhaustive hyperparameter search. The December forecast is extrapolation, not measured accuracy. Review assessment AI-use and data-sharing rules before publishing or submitting.

## Modules
The src package separates loading, preprocessing, feature engineering, splitting, model construction, evaluation, selection and inference. The notebooks are optional interactive views; run from Jupyter with the project environment. The YAML controls LightGBM. `main.py` saves the fitted model in models/final.joblib; `src.predict.predict_saved` supports subsequent inference.
