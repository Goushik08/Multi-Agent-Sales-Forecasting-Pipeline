# Multi-Agent Sales Forecasting Pipeline

A LangGraph pipeline that uses an LLM to preprocess sales data, debugs its own code when it fails, compares forecasting models and predicts the next 7 days.

## Workflow

```mermaid
flowchart TD
    A[Preprocessing planner] --> B[Coder] --> C[Executor]
    C -->|error| D[Debugger] --> C
    C -->|retries used up| X[End]
    C -->|success| E[Checker] --> F[Next task]
    F -->|more tasks| A
    F -->|done| G[Forecast planner] --> H[Forecast executor]
    H --> I[Model checker] --> J[Best model selector]
    J --> K[Tuning agent] --> L[Forecasting agent] --> X
```

## Tech stack

Python, LangGraph, LangChain (OpenAI `gpt-4o-mini`), pandas, NumPy, statsmodels, Prophet, pmdarima, scikit-learn, Rich.

## Setup

1. Install the packages:

```bash
pip install pandas numpy python-dotenv scikit-learn statsmodels prophet pmdarima langchain-openai langgraph rich ipython
```

2. Create a `.env3` file in the project folder. Never commit it.

```
OPENAI_API_KEY=your_key_here
```

3. Add `dataset.csv` with these columns: `date`, `sku`, `location`, `quantity_sold`, `inventory`. The pipeline expects one row per date (a single product and location).

4. Open `Preprocessing_ModelSelection.ipynb` in Jupyter and run all cells in order.

## Outputs

| File | Contents |
|---|---|
| `Final_Data.csv` | Preprocessed data |
| `Forecast_Output.csv` | 7-day forecast |
| `langgraph.png` | Workflow diagram |

## Sample results (30-day dataset)

| Model | MAE | RMSE | MAPE |
|---|---|---|---|
| ARIMA | 1.911 | 2.199 | nan |
| SARIMAX | 1.911 | 2.199 | nan |
| Prophet | 3.441 | 4.066 | 4.702 |

ARIMA was selected. The test set is very small, so these results are only illustrative.

## Known limitations

- Missing values remain after the cleaning step, and outliers are replaced with `NaN` without being filled.
- The last task (duplicate check) is skipped because of an extra `+ 1` in `preprocessing_router`.
- MAPE shows `nan` for ARIMA and SARIMAX.
- Tuned parameters are not applied to the final forecast.
- SARIMAX has no seasonal settings, so it behaves like ARIMA.
- LSTM is listed for datasets over 500 rows but is not implemented.
- LLM-generated code runs through `exec` without a sandbox. Use only non-sensitive data in a safe environment.

## Author

P. Goushik Sam
