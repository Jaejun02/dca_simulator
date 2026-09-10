# DCA Simulator

DCA Simulator helps compare ways to allocate future dollar-cost-averaging contributions across a selected set of assets. It runs locally with a FastAPI backend and a React frontend.

The app is built around a practical planning question:

> Given current holdings, planned future contributions, and a target date, how should future contributions be split across assets under simulated market scenarios?

It is a planning and comparison tool, not a market-prediction engine or a substitute for financial advice.

It uses historical market data, robust risk estimation, scenario generation, and CVaR-based optimization to compare contribution policies across many possible futures, including unfavorable ones.

## What It Does

- Pulls adjusted market prices with `yfinance`.
- Converts daily prices into monthly investment-date returns.
- Cleans only likely idiosyncratic price artifacts.
- Estimates a shrinkage-based mean and covariance model.
- Generates short-horizon scenarios (36 months or less) with stationary block bootstrap and longer-horizon scenarios with adaptive marginals plus a t-copula.
- Doubles the scenario count until the CVaR estimate is stable (first-half vs full-sample CVaR within 1%) or the scenario cap is reached, and reports whether it converged.
- Solves for contribution weights under CVaR tail-risk and HHI diversification constraints, falling through from the selected solver (CLARABEL by default) to ECOS and SCS.
- Falls back to the diversified benchmark when no solver returns a usable solution, or when an unconstrained minimum-risk result has higher tail loss than the benchmark, and says so in the run warnings.
- Reports allocation summaries alongside the benchmark.

## Inputs

The main simulation input includes:

- asset tickers and a market factor ticker,
- start date, objective date, investment cadence, and contribution amount,
- optional current holdings,
- optional minimum and maximum contribution weights,
- optional minimum effective assets constraint,
- CVaR confidence level and optional tail-loss limit,
- solver and random seed settings.

The API provides runnable defaults. The current default asset universe is `SPY`, `AGG`, `IEF`, `TIP`, `BNDX`, `VNQ`, and `TQQQ`, with `VTI` as the default market factor.

## Outputs

Each run returns three allocation summaries:

- **Minimum Risk:** the allocation summary from the lowest-tail-loss optimization pass, subject to active constraints and fallback checks.
- **Target Return:** a growth-oriented allocation summary from either a mean-CVaR trade-off or a wealth maximization pass under a requested CVaR limit.
- **Benchmark:** a diversified feasible baseline used for comparison and fallback.

The reported weights are for future contributions. The optimizer does not force sales of existing holdings.

## Methodology

For the reasoning behind the model, start with [docs/README.md](docs/README.md).
Those notes are written for business readers first, with formulas and implementation notes for technical readers.

Recommended reading order:

1. [DCA Core Logic](docs/theory/00-dca-core-logic.md)
2. [Adaptive Winsorization](docs/theory/01-adaptive-winsorization.md)
3. [Robust Mean-Variance Shrinkage](docs/theory/02-robust-mean-variance-shrinkage.md)
4. [Stationary Block Bootstrap](docs/theory/03-stationary-block-bootstrap.md)
5. [Adaptive Marginals and t-Copula](docs/theory/04-adaptive-marginals-t-copula.md)
6. [Scenario-Based DCA Optimization](docs/theory/05-scenario-based-dca-optimization.md)

## Architecture

- **Backend:** FastAPI, Pydantic, pandas, NumPy, SciPy, statsmodels, scikit-learn, CVXPY, CLARABEL, and `yfinance`.
- **Frontend:** React 19 and Vite.
- **API:** simulations run as background tasks; the client creates a run at `POST /api/runs` and polls `GET /api/runs/{run_id}` for progress and results, plus `/api/defaults` and `/api/health`.
- **Static serving:** after a frontend build, FastAPI serves the built React app from `frontend/dist`.

## Setup

The project expects Python 3.12 or newer. The commands below assume Windows PowerShell and a project virtual environment at `.venv`.

Create the virtual environment if it does not already exist:

```powershell
py -3.12 -m venv .venv
```

Install Python dependencies:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Install project-local Node/npm into `.venv`, then install the frontend packages:

```powershell
.venv\Scripts\nodeenv.exe -p
$env:PATH = "$PWD\.venv\Scripts;$env:PATH"
cd frontend
..\.venv\Scripts\npm.cmd install
```

If `nodeenv` cannot create a `nodejs.exe` alias on Windows, `node.exe` and `npm.cmd` are still enough as long as `.venv\Scripts` is on `PATH`.

## Run

Start the backend:

```powershell
.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

Start the frontend dev server in another shell:

```powershell
$env:PATH = "$PWD\.venv\Scripts;$env:PATH"
cd frontend
..\.venv\Scripts\npm.cmd run dev
```

Open `http://127.0.0.1:5173`.

## Build

Build the React app for FastAPI static serving:

```powershell
$env:PATH = "$PWD\.venv\Scripts;$env:PATH"
cd frontend
..\.venv\Scripts\npm.cmd run build
```

After `frontend/dist` exists, the FastAPI app serves the built UI from `http://127.0.0.1:8000`.

## Tests

Backend tests cover data handling, risk estimation, scenario generation and optimization (including the fallback policy), the API, and an end-to-end simulation run.

Run backend tests:

```powershell
.venv\Scripts\python.exe -m pytest
```

Run the frontend build check:

```powershell
$env:PATH = "$PWD\.venv\Scripts;$env:PATH"
cd frontend
..\.venv\Scripts\npm.cmd run build
```

## Notes and Limits

- Live simulations use `yfinance`; network access is required for real market-data runs.
- Results depend on historical data availability and the selected tickers.
- Scenario results are planning estimates, not forecasts or investment recommendations.
- The app does not directly model taxes, fees, slippage, account rules, or personal suitability.
