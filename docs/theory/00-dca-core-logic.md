# DCA Core Logic

## Step 1: Data Retrieval and Validation

---

**Objective:**

For a user-defined set of securities, retrieve a continuous, validated series of monthly log-returns. (All Pydantic-level validations are assumed complete.)

1. **Download Raw Daily Prices**
    - Retrieve the maximum available daily adjusted-price history for all securities using `yfinance`.
    - If a ticker is invalid, lacks adjusted data, or repeated download attempts fail, terminate the process.
2. **Daily Price Pre-processing and Monthly Mapping**
    - Remove:
        - Non-positive daily prices;
        - Extreme jump-reversal patterns that constitute clear data errors.
    - Convert daily data to monthly prices according to the user's `investment_date_rule`. If the target date is unavailable, choose a valid trading date within a **4-day tolerance**.
    - Current implementation note: date mapping supports `nearest`, `previous`, and `next`; the default policy is `nearest`.
3. **Continuous Monthly Window Extraction**
    - Identify the longest block of consecutive monthly data ending at the latest month.
    - If fewer than **61 consecutive monthly price points** exist (required to compute >=60 monthly log-returns), terminate the process.
4. **Compute Monthly Log-Returns**
    - Derive log-returns from the validated monthly price series.

---

## Step 2: Estimation of Mean and Variance

---

**Objective:** Produce robust, data-error-resistant estimates of the return mean vector and covariance matrix, to be used in the scenario engine and optimization procedures.

1. Apply [Adaptive Winsorization](01-adaptive-winsorization.md) to detect and correct anomalous returns while respecting market-regime structure.
2. Apply [Robust Mean-Variance Shrinkage](02-robust-mean-variance-shrinkage.md) to stabilize mean and covariance estimates.
    - These shrunk parameters are explicitly used downstream, including for **t-copula dependence modelling** in long-horizon scenario generation.

---

## Step 3: Scenario Engine

---

**Objective:** Generate monthly log-return scenarios for the DCA horizon using a method appropriate to the simulation length.

1. Apply:
    - [Stationary Block Bootstrap Scenario Engine](03-stationary-block-bootstrap.md), if DCA horizon is less than or equal to 36 months.
    - [Adaptive Marginals & t-Copula Scenario Engine](04-adaptive-marginals-t-copula.md), otherwise.

---

## Step 4: Weight Optimization

---

**Objective:** Using simulated return paths from Step 3, derive contribution-level weights for risk control, target-return seeking, and benchmark comparison.

1. Apply [Scenario-Based DCA Optimization with Diversification Controls](05-scenario-based-dca-optimization.md) to generate **Minimum Risk**, **Target Return**, and **Benchmark** allocation summaries.
