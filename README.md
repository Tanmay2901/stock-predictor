# Stock Predictor

A machine-learning project that uses historical stock-market data to
create technical indicators, train multiple models, and compare their
next-day predictions.

## Project objective

The project uses historical Apple (`AAPL`) market data to build and
compare:

1. Linear Regression
2. Random Forest
3. Long Short-Term Memory (LSTM)

This is an educational portfolio project. It is not financial advice
and is not intended for live trading.

## Data

Historical daily data is downloaded using `yfinance`.

The dataset contains:

- Open
- High
- Low
- Close
- Adjusted Close
- Volume

The default dataset covers January 2015 through December 2024
(2,516 trading days).

Because the generated CSV is excluded from Git, download it after
cloning the repository:

```powershell
python src\get_data.py
```

## Data-cleaning rules

The data layer:

- Parses dates into real datetime values
- Sorts observations chronologically
- Removes duplicate trading dates
- Removes missing and malformed values
- Rejects zero or negative prices
- Rejects negative trading volume
- Validates the expected CSV schema
- Returns a DataFrame indexed by Date

## Method

### What is predicted

Every model predicts the **next-day return**: the percentage change from
today's close to tomorrow's close. A predicted price is rebuilt from it:

```text
predicted close tomorrow = close today × (1 + predicted return)
```

Returns are used instead of raw prices because raw prices make the task
look deceptively easy. Tomorrow's price is almost always close to
today's, so even a "no change" guess scores a price R² near 0.99 (see
the results below).

### Features

32 technical features, each computed only from data available at the
close of day t:

- Daily returns and log returns, plus returns lagged by 1, 2, 3, 5,
  and 10 days
- 5-, 10-, 20-, and 50-day moving averages and the close's distance
  from each
- 12- and 26-day exponential moving averages, MACD, its signal line,
  and its histogram
- 14-day RSI
- Bollinger Bands (upper, lower, width, %B)
- 10- and 20-day volatility
- Volume change, 10-day average volume, and relative volume
- Intraday high-low range and close-open range

The 50-day average first exists on the 50th trading day, so the first
49 days are warm-up. The final day has no "tomorrow" to predict. That
leaves 2,466 feature rows (16 Mar 2015 to 30 Dec 2024).

### Keeping the test honest (no leakage)

1. **One chronological split.** The first 85% of rows train the models
   (2,096 days, up to 12 Jul 2023). The last 15% are the test period
   (370 days, 13 Jul 2023 onward). The data is never shuffled.
2. **Scalers learn from training rows only.** The test period is scaled
   with training statistics.
3. **Tuning never sees the test period.** Linear Regression and Random
   Forest use 5-fold expanding-window cross-validation
   (`TimeSeriesSplit`) on the training period. Each Linear Regression
   fold refits its own scaler, and trees need no scaling. The LSTM is
   tuned on the last 15% of the training period, with scalers fitted on
   the rows before it.
4. **The test period is used once**, for the final scores.

### Models

| Model | How it is trained |
|---|---|
| Linear Regression | Ordinary least squares on scaled features. Its expected error is estimated with time-series cross-validation first. |
| Random Forest | 300 trees. Grid search over tree depth (3, 5, 8), minimum leaf size (20, 50), and features per split (sqrt, 50%), 12 candidates in all, scored by time-series cross-validation. The winner is refitted on the whole training period. |
| LSTM (PyTorch) | Reads a window of the last 10 or 20 days of features. Grid search over window length and hidden size (32, 64) with dropout 0.2. Each candidate trains with early stopping (patience 10). The winner is retrained on the whole training period for its best number of epochs. |

### Baselines

Two simple rules show what "good" means:

- **Naive Persistence:** tomorrow's close equals today's (a 0% return).
  This is the yardstick for error. It makes no up/down call, so its
  directional accuracy is 0% by definition.
- **Historical Mean:** the average daily return from the training
  period, predicted every day. That average is positive, so this means
  "always predict up". It is the yardstick for directional accuracy.

### Metrics

- **Return RMSE and MAE:** the typical size of the error in the
  predicted daily return (lower is better). These are the main scores.
- **Return R²:** below 0 means worse than always predicting the test
  period's average return.
- **Price RMSE, MAE, and R²:** the same errors in dollars, for intuition.
- **Directional accuracy:** the share of days whose up/down move was
  called correctly. Days with no price change are skipped.

## Results

Test period: 370 predictions, made after each close from 13 Jul 2023
to 30 Dec 2024, each for the next trading day. The price rose on 56.1%
of the days that moved.

| Model | Return RMSE | Return MAE | Return R² | Price RMSE | Price R² | Directional accuracy | RMSE vs naive |
|---|---|---|---|---|---|---|---|
| Naive Persistence | 0.01363 | 0.01006 | −0.004 | $2.71 | 0.987 | no call | 0.00% |
| Historical Mean | 0.01360 | 0.00997 | −0.000 | $2.70 | 0.988 | 56.1% | −0.17% |
| Linear Regression | 0.01386 | 0.01024 | −0.038 | $2.76 | 0.987 | 48.2% | +1.71% |
| Random Forest | 0.01369 | 0.01007 | −0.013 | $2.72 | 0.987 | 52.3% | +0.45% |
| LSTM | 0.01385 | 0.01024 | −0.037 | $2.75 | 0.987 | 48.2% | +1.62% |

Tuning chose:

- **Random Forest:** depth 3, minimum leaf size 50, 50% of features per
  split (cross-validation RMSE 0.01849).
- **LSTM:** 20-day window, hidden size 32, best after 7 epochs
  (validation RMSE 0.01992).
- **Linear Regression:** cross-validation RMSE 0.02265 (standard
  deviation 0.00388 across the 5 folds).

### What the results mean

- **No model beats the simple baselines.** Every approach is off by
  about 1.36 to 1.39 percentage points on a typical day. The Random
  Forest comes closest, with an error 0.45% larger than simply
  predicting "no change". Linear Regression and the LSTM are about 1.6
  to 1.7% worse.
- **The models play it safe.** Real daily moves ranged from −4.8% to
  +7.3%, but no model ever predicted a move larger than 0.85% either
  way. With no reliable signal, staying close to zero keeps the error
  lowest.
- **The direction calls show no real skill.** The Random Forest calls
  52.3% of directions correctly: above a coin flip, but below the 56.1%
  from always predicting "up", because AAPL rose on most days of the
  test period. Linear Regression and the LSTM both score 48.2%.
- **A high price R² is meaningless here.** Every row, including "no
  change", scores a price R² of about 0.987. A stock predictor that
  reports only price accuracy can look excellent while having learned
  nothing about tomorrow's move.
- **The tuning tells the same story.** The Random Forest search
  preferred the shallowest trees and the largest leaves, which average
  over the most days. The LSTM's validation error stopped improving
  after 7 epochs while its training error kept falling: it was
  memorising noise rather than finding a pattern.

These results match what finance research generally finds: past prices
and technical indicators carry very little information about the next
day's return. The value of the project is in measuring that honestly,
with leakage-free evaluation, fair baselines, and the right target.

### Charts

The pipeline saves these charts in `outputs/plots/`:

| File | Shows |
|---|---|
| `model_comparison.png` | Return RMSE and directional accuracy for every model and baseline |
| `price_predictions.png` | Predicted vs actual closing price for the last 90 test days, one panel per model |
| `return_scatter.png` | Predicted vs actual daily return. Every model predicts small moves, while the real moves range from −4.8% to +7.3%. |
| `feature_importance.png` | The 15 features the Random Forest used most |
| `lstm_training.png` | Training and validation loss per epoch, with the early-stopping point |

### Limitations

- One stock and one test period. Other periods or tickers can rank the
  models differently.
- Only price and volume features are used: no news, earnings, or
  macroeconomic data.
- Several features are price levels (moving averages, Bollinger Bands).
  On 44% of test days AAPL closed above the highest close in the
  training period ($193.97), so those features take values the models
  never saw.
- Random Forest importances are impurity-based, which can favour
  continuous, noisy features.
- Directional accuracy ignores the size of moves and trading costs, so
  it is not a measure of trading profit.

## Project structure

```text
stock_predictor/
├── data/
│   └── aapl.csv              # downloaded by get_data.py
├── notebooks/
├── outputs/                  # written by the pipeline
│   ├── models/               # saved models
│   ├── plots/                # charts
│   ├── results.csv           # comparison table
│   ├── predictions.csv       # every test-day prediction
│   ├── rf_tuning.csv         # every Random Forest candidate
│   ├── lstm_tuning.csv       # every LSTM candidate
│   └── run_summary.json      # dates, sizes, tuning choices, metrics
├── src/
│   ├── __init__.py
│   ├── get_data.py           # downloads AAPL history
│   ├── data_loader.py        # loads, validates, and cleans
│   ├── features.py           # 32 features and next-day targets
│   ├── split.py              # chronological split and scaling
│   ├── classical_models.py   # Linear Regression and Random Forest
│   ├── lstm_model.py         # sequences and LSTM training/tuning
│   ├── evaluate.py           # metrics, baselines, and charts
│   ├── run_check.py          # Milestone 6 check (Linear Regression)
│   └── main.py               # runs the complete pipeline
├── test/
│   ├── test_data_loader.py
│   ├── test_features.py
│   ├── test_split.py
│   ├── test_classical_models.py
│   ├── test_lstm_model.py
│   ├── test_evaluate.py
│   └── test_main.py
├── pytest.ini
├── README.md
└── requirements.txt
```

## Setup on Windows

Create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

The LSTM uses PyTorch and runs fine on a CPU. On Linux, `pip` downloads
the large GPU (CUDA) build by default. To get the smaller CPU-only
build, install it before the requirements with
`python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`.

Download the dataset:

```powershell
python src\get_data.py
```

## Running the project

Run the complete pipeline (about 1 to 2 minutes on a laptop):

```powershell
python -m src.main
```

It prints each step and the results table, then writes the files listed
under `outputs/` above. Options:

```powershell
python -m src.main --quick          # tiny tuning grids, a few seconds
python -m src.main --test-size 0.2  # use a larger test period
python -m src.main --seed 7         # different random seed
python -m src.main --help
```

Run individual stages to inspect them:

```powershell
python src\data_loader.py   # cleaned data summary
python src\features.py      # feature summary
python src\split.py         # split and scaling checks
python -m src.run_check     # Linear Regression only
```

Run the tests (65 tests, about 20 seconds):

```powershell
python -m pytest -v
```

## Current status

- Milestone 1: Environment and historical dataset complete
- Milestone 2: Project architecture complete
- Milestone 3: Data loading, validation, and cleaning complete
- Milestone 4: Feature engineering complete
- Milestone 5: Chronological splitting and scaling complete
- Milestone 6: Linear Regression complete
- Milestone 7: Random Forest complete
- Milestone 8: LSTM complete
- Milestone 9: Evaluation and charts complete
- Milestone 10: Full pipeline complete
