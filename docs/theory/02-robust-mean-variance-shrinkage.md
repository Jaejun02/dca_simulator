# Robust Mean-Variance Shrinkage

---

## Purpose and Design Principles

---

The goal of this procedure is to **stabilize the inputs for portfolio optimization** by mitigating the effects of estimation error (noise) inherent in finite financial time series. Standard sample estimators for mean and covariance are unbiased but often exhibit high variance, leading to "error maximization," where optimizers aggressively allocate capital to assets with the most optimistic (and likely erroneous) data artifacts.

This module implements a **Dual Shrinkage** framework to correct two distinct statistical failures:

1. **The "Mean" Failure (Noise Dominance):** Historical average returns are poor predictors of future returns. We shrink them toward a robust **Equilibrium Prior** (Reverse-CAPM) to prevent chasing past noise.
2. **The "Covariance" Failure (Ill-Conditioning):** When the number of assets ($N$) is large relative to the history length ($T$), the sample covariance matrix becomes unstable. We shrink it toward a structured target to ensure mathematical invertibility and stability.

- **Why do we reject the standard Sample Estimators?**

    The standard sample mean ($\widehat{\mu}$) and sample covariance ($S$) are unbiased, but in finite samples, they are functionally unusable for optimization.

    | **The Problem** | **The Mechanism** | **Evidence** |
    | --- | --- | --- |
    | **"Error Maximization"** | An optimizer looks for assets with high return and low risk. In a noisy dataset, the assets with the highest historical returns are often just the "luckiest" (large positive estimation errors). The optimizer confuses luck for skill and over-allocates to them. | [**Michaud (1989)**](https://www.tandfonline.com/doi/abs/10.2469/faj.v45.n1.31) famously termed MVO an "error maximization" process, demonstrating that optimized portfolios often underperform equal-weighted portfolios out-of-sample because they bet heavily on estimation errors. |
    | **The Estimation Asymmetry** | Mean returns are significantly harder to estimate than variances. To cut the standard error of the mean in half, you need 4x the data length. To estimate the mean drift of a stock with 1% accuracy, one might need centuries of data, whereas variance stabilizes with high-frequency data. | [**Merton (1980)**](https://ideas.repec.org/a/eee/jfinec/v8y1980i4p323-361.html) proved that while variance can be estimated precisely using intra-day or daily data, expected returns are extremely noisy and require very long time horizons to reach statistical significance. |
    | **The Curse of Dimensionality** | As the number of assets ($N$) grows, the number of pairwise correlations to estimate grows quadratically ($N^2$). If $N$ is close to the sample size $T$, the sample covariance matrix becomes ill-conditioned (singular), causing the optimizer to find "fake" arbitrage opportunities (risk-free loops) that don't exist. | [**Ledoit & Wolf (2004)**](https://doi.org/10.3905/jpm.2004.110) showed that for large portfolios, the sample covariance matrix systematically underestimates risk in certain directions, leading to extreme and unstable weights. Shrinkage restores the "condition number" of the matrix. |

---

## 0. Notation and Setup

---

### 0.1 Core notation

- $R_t \in \mathbb{R}^n$: Monthly return vector of $n$ assets at time $t$.
- $T$: Total number of time periods (months).
- $w_{\text{mkt}} \in \mathbb{R}^n$: Vector of market capitalization weights.
- $S^*$: Target annualized Sharpe ratio of the market (prior belief).

### 0.2 Sample Estimators

The standard inputs are defined as:

$$
\widehat{\mu} = \frac{1}{T} \sum_{t=1}^T R_t
$$

$$
S = \frac{1}{T-1} \sum_{t=1}^T (R_t - \widehat{\mu})(R_t - \widehat{\mu})^\top
$$

---

## 1. Covariance Shrinkage (Ledoit-Wolf)

---

To address the instability of the sample covariance matrix $S$ (which may be singular or ill-conditioned if $n$ is large relative to $T$), we utilize the **Ledoit-Wolf estimator**.

### 1.1 The Estimator

We replace $S$ with a weighted average of the sample covariance and a structured target matrix $F$:

$$
\widehat{\Sigma}_{\mathrm{LW}} = (1 - \alpha) S + \alpha F
$$

Where:

- $F$ is the **Shrinkage Target**, typically a scaled identity matrix $F = \bar{s} I$ (assuming constant variance and zero correlation) or a constant-correlation matrix.
- $\alpha \in [0,1]$ is the optimal shrinkage coefficient.

- **How is $\alpha$ determined?**

    The coefficient $\alpha$ is not an arbitrary hyperparameter. It is analytically derived to minimize the expected distance (Frobenius norm) between the estimator and the true population covariance matrix. [Ledoit & Wolf (2004)](https://doi.org/10.3905/jpm.2004.110) provide the closed-form solution where $\alpha$ increases as the ratio of valid signals to estimation noise decreases.


---

## 2. Equilibrium Mean (The Stable Prior)

---

For the mean vector, we do not trust $\widehat{\mu}$ fully. We construct a stable "Equilibrium Mean" ($\pi$) derived from the Reverse Capital Asset Pricing Model (Reverse CAPM). This represents the returns the market *would* expect if the current market capitalization weights were perfectly optimal.

### 2.1 Market Portfolio Weights ($w_{\text{mkt}}$)

The equilibrium view relies on a "Market Portfolio" constructed from market capitalizations ($m_i$). We compute the weights $w_{\text{mkt}, i}$ as follows:

$$
w_{\text{mkt}, i} = \frac{m_i}{\sum_{j=1}^n m_j}
$$

Handling Missing Data:

We apply specific logic to handle assets with missing or unavailable capitalization data to ensure the market portfolio remains computable:

1. **Partial Missing Data:** If a specific asset $i$ has no market cap or fund asset data ($m_i$ is not retrievable), we impute the missing value with the **median available** capitalization or asset value from the rest of the selected universe, then renormalize all weights to sum to 1.
2. **Total Missing Data:** If *no* assets have market cap or fund asset data (or the sum of available values is 0), we revert to **Equal Weights** ($1/N$) as the maximum-entropy fallback.

Median imputation is the intended theory because partial metadata failure should not force an otherwise valid asset to have zero economic footprint in the equilibrium prior.

### 2.2 Market Risk Aversion ($\delta$)

Next, we determine the implied risk aversion of the aggregate market. We assume the market targets a long-term annualized Sharpe ratio $S^*$ (typically $0.5$ for equities).

1. Calculate market portfolio variance (monthly):

    $$
    \sigma_{\text{mkt, m}}^2 = w_{\text{mkt}}^\top \widehat{\Sigma}_{\mathrm{LW}} w_{\text{mkt}}
    $$

2. Annualize volatility:

    $$
    \sigma_{\text{mkt, ann}} = \sqrt{12 \cdot \sigma_{\text{mkt, m}}^2}
    $$

3. Compute Implied Risk Aversion:

    $$
    \delta = \frac{S^*}{\sigma_{\text{mkt, ann}}}
    $$


If $\delta < 0$ (due to negative target Sharpe or data errors), clamp $\delta$ to a small positive $\epsilon$ (e.g., $10^{-8}$). This is because risk aversion cannot be negative in a rational equilibrium framework; negative $\delta$ would imply investors pay to take risk.

- **Why derive $\delta$ from a target Sharpe Ratio?**

    Directly estimating the market's risk premium is noisy. By fixing a prior belief-"The market offers roughly 0.5 units of return per unit of risk"-we stabilize the magnitude of our return estimates. If market volatility rises, $\delta$ falls, preventing our equilibrium return estimates from exploding purely due to volatility spikes.


### 2.3 The Equilibrium Vector ($\pi$)

The equilibrium return vector is defined as:

$$
\pi = \delta \widehat{\Sigma}_{\mathrm{LW}} w_{\text{mkt}}
$$

- **Why use the Black-Litterman prior?**

    Black & Litterman (1992) argued that large deviations from market-cap weights in optimization usually stem from estimation error in $\widehat{\mu}$. The vector $\pi$ is the unique return vector that requires no trading away from the market portfolio. It is "neutral" and physically consistent with market clearing prices.


---

## 3. Dynamic Mixing: The Adaptive Shrinkage

---

We blend the noisy sample mean $\widehat{\mu}$ and the stable equilibrium mean $\pi$ using a weight $\lambda(n)$ that adapts to the effective sample size $n$.

$$
\mu_{\text{shrunk}}(n) = (1 - \lambda(n)) \widehat{\mu} + \lambda(n) \pi
$$

### 3.1 Inverse-Variance Interpolation

The variance of the sample mean scales with $1/n$ (specifically, Standard Error $\propto 1/\sqrt{n}$, Variance $\propto 1/n$). Therefore, we interpolate the shrinkage intensity linearly in the domain of $1/n$ rather than $n$.

Define the inverse sample size $x(n) = 1/n$. We set hyperparameters $n_{\min}$ (too noisy) and $n_{\max}$ (sufficient data), defining bounds $x_{\max} = 1/n_{\min}$ and $x_{\min} = 1/n_{\max}$.

Calculate the interpolation factor $t(n)$:

$$
t(n) = \frac{x(n) - x_{\min}}{x_{\max} - x_{\min}}
$$

### 3.2 The Shrinkage Function

The final shrinkage weight is defined piecewise:

$$
\lambda(n) =
\begin{cases}
\lambda_{\max}, & n \le n_{\min} \quad \text{(Maximum Shrinkage)} \\
\lambda_{\min} + t(n)(\lambda_{\max} - \lambda_{\min}), & n_{\min} < n < n_{\max} \quad \text{(Interpolation)} \\
\lambda_{\min}, & n \ge n_{\max} \quad \text{(Minimum Shrinkage)}
\end{cases}
$$

The constant values are given as below:

| **Parameter** | **Symbol** | **Recommended Value** | **Interpretation** |
| --- | --- | --- | --- |
| **Min Samples** | $n_{\min}$ | **60** (5 years) | The "Hard Floor." This is the minimum sample window for which the mean/variance shrinkage can be triggered. |
| **Max Samples** | $n_{\max}$ | **120** (10 Years) | The "Regime Horizon." Beyond 10 years, data often becomes stale due to structural market changes (regime shifts), outweighing the statistical benefit of the larger sample. |
| **Max Shrinkage** | $\lambda_{\max}$ | **0.70** (70%) | **Heavy Anchor.** When $n \le 60$, we put 70% weight on the Equilibrium (Market) view and only 30% on the noisy data. |
| **Min Shrinkage** | $\lambda_{\min}$ | **0.30** (30%) | **Permanent Tether.** Even with 10+ years of data, we never fully trust the sample mean. We keep a 30% anchor to the Equilibrium to prevent "optimizer drift." |
- **Why interpolate on $1/n$?**

    Linear interpolation on $n$ would decrease shrinkage too slowly for small samples. Since the uncertainty of the mean estimator (variance) decays with $1/n$, operating in harmonic space ($1/n$) ensures the shrinkage decays at the same rate as the statistical noise.
