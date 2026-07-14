# NVIDIA Six-Month Stock Price Forecasting

This project compares statistical and deep-learning models for forecasting NVIDIA's adjusted closing price over the next **126 trading days**, approximately six months.

The main purpose of the project is not to assume that a complex model will perform best, but to compare each model using the same chronological and leakage-safe evaluation process.

## Models

- Persistence baseline
- ARIMA
- Long Short-Term Memory network (LSTM)
- Gated Recurrent Unit network (GRU)

## Dataset

Daily NVIDIA market data are downloaded with `yfinance`.

- Ticker: `NVDA`
- Date range: January 2015 to July 2026
- Observations before feature engineering: 2,896
- Observations after feature engineering: 2,847
- Forecast horizon: 126 NYSE trading days
- Lookback window: 126 trading days

The notebook validates the locally cached dataset before reusing it. If the required columns or date coverage are incomplete, the data are downloaded again.

## Features

The LSTM and GRU models use the following stationary or relative features:

- Log returns
- Log change in trading volume
- 20-day moving-average ratio
- 50-day moving-average ratio
- 20-day rolling volatility
- 20-day momentum
- 14-day RSI
- Daily high-low range
- Daily open-close range

The final neural models exclude the absolute log-price level because it did not improve validation performance.

## Evaluation design

The project uses chronological evaluation to avoid using future information during model training.

1. Neural-network features and model configurations are tuned on an earlier validation period.
2. Five rolling development folds are used for model comparison.
3. The best model is selected using mean 126-day normalized RMSE.
4. A separate final 126-day holdout is evaluated only after the model choices are fixed.
5. The models are then fitted on all available historical data to generate the future forecast.

Feature and target scalers are fitted only on data available before each forecast period.

## Evaluation metrics

The primary model-selection metric is **normalized RMSE**, calculated relative to the price at the forecast origin.

Additional metrics include:

- RMSE
- MAE
- MAPE
- sMAPE
- MASE
- Endpoint percentage error
- Directional accuracy
- Errors at 21, 63, and 126 trading days

## Results

### Development-fold performance

| Model | Mean NRMSE | Mean Path RMSE | Mean Path MAE |
|---|---:|---:|---:|
| Persistence | **29.39%** | **21.48** | **18.75** |
| GRU | 31.67% | 27.13 | 23.80 |
| LSTM | 32.16% | 27.75 | 24.35 |
| ARIMA | 34.76% | 28.32 | 24.95 |

Persistence achieved the lowest average development-fold normalized RMSE and was selected before the final holdout was evaluated.

### Final holdout performance

| Model | NRMSE | Path RMSE | Path MAE | 126-day direction |
|---|---:|---:|---:|---|
| Persistence | **8.58%** | **16.20** | **12.81** | Incorrect |
| ARIMA | 8.63% | 16.29 | 12.84 | Incorrect |
| LSTM | 19.43% | 36.69 | 32.17 | Correct |
| GRU | 19.57% | 36.97 | 32.37 | Correct |

Persistence and ARIMA performed almost identically on the holdout period. LSTM and GRU predicted the upward direction correctly, but both substantially overestimated the size of the price increase.

The main finding is that the simpler baselines were more reliable than the tested deep-learning models for this six-month forecasting problem.

## Selected neural-network configurations

### LSTM

- Architecture: two LSTM layers followed by dense layers
- Units: 32 and 16
- Dropout: 0.20
- Learning rate: 0.0005
- Training loss: Huber
- Trainable parameters: 17,790
- Final training epochs: 8

### GRU

- Architecture: two GRU layers followed by dense layers
- Units: 64 and 32
- Dropout: 0.30
- Learning rate: 0.0005
- Training loss: Huber
- Trainable parameters: 34,110
- Final training epochs: 11

All tuning candidates were compared using the same validation-path NRMSE, regardless of the loss function used during training.

## Forecast uncertainty

The notebook includes:

- ARIMA 95% confidence intervals
- Monte Carlo dropout ranges for LSTM and GRU
- A development-based empirical absolute-error band for the selected model

The empirical band achieved 98.4% coverage on the final holdout, with an average width of $68.21. These intervals describe model uncertainty and historical error behaviour; they should not be interpreted as guaranteed future price ranges.

## Repository structure

```text
nvda-six-month-forecasting/
├── README.md
├── requirements.txt
├── nvda_six_month_forecasting.ipynb
├── data/
├── outputs/
│   ├── nvda_development_model_summary.csv
│   ├── nvda_final_holdout_metrics.csv
│   ├── nvda_final_holdout_forecasts.csv
│   └── nvda_final_126_trading_day_forecast.csv
└── models/
```

The trained `.keras` model files can be omitted from GitHub if repository size is a concern. They can be recreated by running the notebook.

## Installation

Create and activate a Python environment, then install the required packages:

```bash
pip install -r requirements.txt
```

Main dependencies include:

- TensorFlow
- yfinance
- pandas
- NumPy
- scikit-learn
- statsmodels
- pandas-market-calendars
- Matplotlib
- joblib

The final notebook was executed with TensorFlow 2.20.0. A GPU-enabled Google Colab runtime is recommended for faster LSTM and GRU training.

## Running the project

1. Install the required packages.
2. Open `nvda_six_month_forecasting.ipynb`.
3. Run all cells from the beginning.
4. The notebook will download or validate the cached NVIDIA data.
5. Generated tables, forecasts, diagnostics, scalers, and model files will be saved in the `outputs`, `data`, and `models` folders.

The full configuration uses:

```python
QUICK_RUN = False
```

Use the quick-run setting only for checking whether the notebook executes correctly.

## Limitations

- The models use historical market data only.
- Earnings, news, macroeconomic variables, and market sentiment are not included.
- The final holdout represents one six-month market period.
- Some validation targets overlap and are therefore not fully independent.
- Monte Carlo dropout ranges are not calibrated prediction intervals.
- Results for NVIDIA should not be generalized to other stocks without further testing.

## Conclusion

For the evaluated periods, Persistence and ARIMA were more robust than the LSTM and GRU models. The deep-learning models captured the broad upward direction on the final holdout but produced much larger price errors.

This result highlights the importance of comparing complex models against simple baselines and evaluating financial forecasts using chronological, leakage-safe backtesting.

## Disclaimer

This project was developed for academic and portfolio purposes. The forecasts are not financial advice and should not be used as the sole basis for investment decisions.
