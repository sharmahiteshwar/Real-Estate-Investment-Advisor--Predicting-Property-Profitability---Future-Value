# Real Estate Investment Advisor

An end-to-end Streamlit machine learning project that predicts whether an Indian residential property is a good investment and estimates its five-year future value.

## What It Includes

- Data-driven feature engineering for price per square foot, property age, amenities, growth, ROI, and investment quality.
- Two scikit-learn pipelines:
  - `HistGradientBoostingRegressor` for five-year future value.
  - `HistGradientBoostingClassifier` for investment recommendation.
- A Streamlit dashboard with market-aware inputs, verdicts, ROI, future value, and city benchmark charts.
- Tests for feature generation and input construction.

## Project Structure

```text
app.py
data/raw/india_housing_prices.csv
models/
src/real_estate_advisor/
tests/
requirements.txt
```

## Setup

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt
```

## Train

```powershell
$env:PYTHONPATH="src"
python -m real_estate_advisor.train
```

The training command writes `models/advisor_bundle.joblib`.

## Run

```powershell
$env:PYTHONPATH="src"
streamlit run app.py
```

If the model bundle is missing, the app trains a sampled model on first launch.

## Test

```powershell
$env:PYTHONPATH="src"
pytest
```

