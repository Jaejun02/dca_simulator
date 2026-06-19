# Adaptive Winsorization

---

## Purpose and Design Principles

---

The goal of this procedure is to **detect and surgically cap clearly pathological idiosyncratic spikes** in monthly asset returns (bad ticks, stale prints, erroneous corporate-action adjustments, obvious data glitches) while preserving:

1. Genuine **heavy-tail behaviour** typical of financial returns,
2. Genuine **systemic crisis behaviour** (stress months), and
3. The core **asset structure** (beta, residual centering, volatility).

Operationally, winsorization is treated as a **last-resort data-cleaning tool**, not as a general device to "Gaussianize" returns.

- **Why treat winsorization as rare, tail-only data cleaning?**

    Empirical studies across many markets show that financial returns are **leptokurtic and heavy-tailed**: extreme moves occur more often than under a normal distribution. [Cont (2001)](https://www.stat.rice.edu/~dobelman/courses/texts/stylized.cont.2001.pdf) summarizes these as "stylized facts" across equities, FX, and futures. More recent analyses (e.g., [Szczygielski 2023](https://ideas.repec.org/a/bdy/modfin/v1y2023i1p35-55id8.html)) and actuarial studies on [S&P 500 extremes](https://www.soa.org/digital-publishing-platform/emerging-topics/analysis-of-2020/) document that excess kurtosis is a permanent feature of markets. Because these extremes are often **economically meaningful** (crashes, liquidity events, macro shocks), an algorithm that aggressively clips all tails destroys information relevant to risk. Winsorization is therefore confined to cases where there is strong evidence of **data contamination**, distinct from plausible market volatility.


---

## 0. Notation and Robust Scale

---

### 0.1 Core notation

- $r_{t,i}$: monthly log return of asset $i$ at time $t$
- $mkt_t$: monthly log return of a broad market factor
- $\alpha_i, \beta_i$: regression intercept and beta of asset $i$
- $\epsilon_{t,i}$: idiosyncratic residual
- $S_t\in\{0,1\}$: stress month indicator (1 = stress month)
- $N_\text{ns}$: number of **non stress** months

### 0.2 Robust scale via MAD

For any series $x$, define the **median absolute deviation**:

$$
\text{MAD}(x)=\text{med}(|x-\text{med}(x)|)
$$

Define a robust scale estimate on the standard-deviation scale via:

$$
s_\text{rob}(x)=c_\text{MAD}\cdot\text{MAD}(x),\qquad c_\text{MAD}=\frac{1}{\Phi^{-1}(0.75)}\approx1.4826
$$

We will write $s_\text{rob}$ with the underlying series clear from context.

- **Why MAD, why the constant 1.4826?**

    The MAD is a classical robust scale estimator with a breakdown point of 50%, making it resilient to the very outliers we intend to detect. For normally distributed data, $\text{MAD} \approx 0.675\sigma$. Multiplying by $1.4826=1/0.675$ yields an estimator that is consistent for $\sigma$ under normality, allowing us to use standard "sigma-based" intuition (e.g., $3\sigma$ thresholds) while remaining robust to contamination.


---

## 1. Stress Month Detection (Market-Level Gate)

---

Stress months are those when the **broad market** exhibits exceptionally large moves. We generally preserve data in these months, as large asset moves are likely to be genuine systemic events.

### 1.1 Compute robust market scale

1. Take the full history of monthly market returns $mkt_t$.
2. Compute robust scale:

    $$
    s_\text{mkt}=s_\text{rob}(mkt_t)=1.4826\cdot\text{MAD}(mkt_t)
    $$


### 1.2 Define stress thresholds

For absolute market returns $|mkt_t|$, define two candidate thresholds:

1. **Quantile-based threshold**

    $$
    c_q=Q_{0.99}(|mkt_t|)
    $$

    (The empirical 99th percentile of absolute monthly market moves).

2. **Robust $\sigma$ threshold**

    $$
    c_z=3\cdot s_\text{mkt}
    $$

3. **Final stress threshold**

    $$
    c_\text{stress}=\text{max}(c_q, c_z)
    $$


### 1.3 Tag stress months

Define a binary stress indicator:

$$
S_t=\begin{cases}1,&|mkt_t|>c_\text{stress}\\0,&\text{otherwise}\end{cases}
$$

Winsorization is generally applied only to months with $S_t=0$.

---

## 2. Residualization: Isolating Idiosyncratic Noise

---

We aim to winsorize only **idiosyncratic spikes**, not market-driven moves. We therefore first strip out market exposure using a robust model that accounts for asset-specific drift (alpha).

### 2.1 Estimate Robust Beta with Intercept

For each asset $i$, estimate $\alpha_i$ and $\beta_i$ using **Robust Linear Regression** (e.g., MM-estimation or Huber loss minimization):

$$
r_{t,i} = \alpha_i + \beta_i \cdot mkt_t + \epsilon_{t,i}
$$

- **Why include an intercept ($\alpha$)?**

    Forcing regression through the origin (setting $\alpha=0$) assumes the asset has zero idiosyncratic drift. However, assets often exhibit structural momentum, decline, or carry that is independent of the market. If we force $\alpha=0$, this drift is erroneously captured in the $\beta$ estimate or the residual volatility, creating Omitted Variable Bias. By including $\alpha$, we ensure $\beta$ captures true co-movement, and $\epsilon$ captures true noise.

- **Why Robust Regression?**

    Standard OLS minimizes squared errors, meaning a single outlier can rotate the regression line significantly. Robust regression minimizes a loss function less sensitive to outliers (like absolute deviation), ensuring the $\beta$ represents the "bulk" of the data, not the outliers we are trying to detect.


### 2.2 Compute residuals and non-stress subset

1. Compute idiosyncratic residuals for all months (discarding the intercept, as we only want to clean the noise, not the drift):

    $$
    \epsilon_{t,i} = r_{t,i} - (\alpha_i + \beta_i \cdot mkt_t)
    $$

2. Restrict to **non-stress** months for gating logic:

    $$
    \epsilon_{t,i}^{\text{ns}}=\{\epsilon_{t,i}:S_t=0\},\qquad N_\text{ns}=|\epsilon_{t,i}^{\text{ns}}|
    $$


---

## 3. Gating: When is Winsorization Allowed?

---

Winsorization is only enabled if the non-stress residuals show clear evidence of contamination.

| **Gate** | **Requirement** | **Justification** |
| --- | --- | --- |
| **Global Gate (Kurtosis)** | If $N_{ns} \ge 60$, require $\kappa_\text{excess}(\epsilon^{\text{ns}}) > 1.2$. (Otherwise, the gate is skipped.) | This test confirms the residual distribution is significantly **heavy-tailed**, deviating from a normal distribution, before cleaning is attempted. A threshold of 1.2 acts as a statistically robust confirmation that the asset's returns are prone to outliers beyond normal sampling variation. |
| **Local Gate ($6\sigma$ Spikes)** | Let $s_{\text{rob}} = 1.4826 \cdot \text{MAD}(\epsilon^{\text{ns}})$. Count outliers where $\lvert \epsilon^{\text{ns}}_t \rvert > 6.0 \cdot s_{\text{rob}}$. Require $N_{\text{out}} \ge \max(2, \lfloor 0.005 \cdot N_{\text{ns}} \rfloor)$. | The threshold of 6.0 standard deviations (calculated using the robust $s_{\text{rob}}$) defines an extreme event unlikely to be genuine market behavior. The requirement that $N_{\text{out}}$ be at least 2 (or 0.5% of the non-stress history) prevents winsorization from being triggered by a singular, potentially real, extreme observation, thus targeting a **pattern** of persistent data error. |

If either condition fails (and the Kurtosis Gate applies), **winsorization is disabled**.

---

## 4. Adaptive Soft Cap Selection

If both gates pass, an asset-specific, adaptive soft cap is calculated and applied.

### 4.1 Cap Selection

The soft cap $L_i$ balances robust statistical thresholds with empirical quantiles:

1. **Robust Floor:** $L_{\text{min}} = 6.0 \cdot s_{\text{rob}}$.
2. **Far-Tail Quantile:** $\hat{q} = Q_{1-f_{\text{max}}}(|\epsilon^{\text{ns}}|)$, where $f_{\text{max}} = 0.005$ (0.5%).
3. **Final Cap:** $L_i = \max(L_{\text{min}}, \hat{q})$.

    **Cap Logic ($\max(6\sigma,\text{quantile})$):** This is an **Adaptive Soft Cap**. If the data is clean, the cap defaults to $L_{\text{min}}$ (a very high threshold, effectively disabling clipping). If a massive outlier exists (e.g., $50\sigma$) or if the data is in a high volatility regime, the $\hat{q}$ quantile is often much larger than $6\sigma$, ensuring the outlier is capped to a lower value but *not* dragged down to a fixed, low threshold. This preserves the genuine heaviness of the tail while removing physically impossible noise.


### 4.2 Apply Winsorization

For each month $t$ in Non-Stress periods ($S_t=0$):

$$
\epsilon_{t,i}^\text{win}=\begin{cases}\text{sign}(\epsilon_{t,i})\cdot L_i, & |\epsilon_{t,i}|>L_i \\ \epsilon_{t,i},&\text{otherwise}.\end{cases}
$$

Reconstruct returns:

$$
r_{t,i}^\text{win} = \alpha_i + \beta_i \cdot mkt_t + \epsilon_{t,i}^\text{win}
$$

Stress months ($S_t=1$) are preserved as raw.

---

## 5. Post-Winsorization Integrity Checks (Safety Revert)

---

We must ensure winsorization cleans noise without destroying signal. We prioritize **Median** stability over Mean stability, as correcting a large outlier *should* change the mean but *should not* move the median of the distribution.

### 5.1 Distributional Stability (Median-Centric)

Compare pre-winsorization residuals ($\epsilon^\text{prev}$) and post-winsorization residuals ($\epsilon^\text{post}$).

**Check 1: Median Shift (The "Do No Harm" Test)** Winsorization affects tails. If the center of the distribution moves, we have cut too deep.

$$
| \text{med}(\epsilon^\text{post}) - \text{med}(\epsilon^\text{prev}) | \le 0.05 \cdot s_\text{prev}
$$

- **Why Median and not Mean?**

    If we successfully remove a massive data error (e.g., a +1000% return due to a decimal error), the mean must change significantly. Penalizing mean shift prevents the correction of genuine errors. The Median, being robust, should remain stable if we are only touching the tails.


**Check 2: Volatility Preservation** We ensure the robust volatility (the width of the "normal" distribution) has not collapsed.

$$
\left| \frac{s_\text{rob}(\epsilon^\text{post}) - s_\text{rob}(\epsilon^\text{prev})}{s_\text{rob}(\epsilon^\text{prev})} \right| \le 0.10
$$

### 5.2 Beta Stability (Sanity Check)

Re-estimate beta on winsorized data ($\beta_\text{post}$).

$$
|\beta_\text{post}-\beta_\text{prev}|\le0.05\cdot|\beta_\text{prev}|+\beta_\text{abs\_floor}
$$

Current implementation note: $\beta_\text{abs\_floor}=0.02$.

**Exception (The Signal Waiver)**: If the $R^2$ of the regression increases significantly (e.g., $\Delta R^2 > 0.10$) post-winsorization, we **waive** the beta stability check.

- Why do we waive beta stability check?

    If a data error was dragging the beta down (noise), and removing it reveals the true beta (signal), the beta *should* change, and the model fit ($R^2$) should improve. We accept beta changes that improve model explanatory power.


**Final Action:** If any non-waived check fails, revert to raw data.
