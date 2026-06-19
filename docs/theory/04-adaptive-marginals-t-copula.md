# Adaptive Marginals & t-Copula Scenario Engine

---

## Purpose and Design Principles

---

This engine generates multi-asset monthly log-return scenarios for long horizons ($H > 36$ months). It overcomes the limitations of purely Gaussian models by employing a **two-layer distributional model**:

1. **Adaptive Marginals:** Assets are modeled as **Student-t** if they exhibit statistically significant heavy tails, or **Normal** otherwise.
2. **t-Copula Dependence:** A dependence structure that captures **tail dependence** (co-movement during extreme events), which Gaussian copulas fail to capture.

The design is anchored in the "Stylized Facts" of financial returns [Cont (2001)](https://www.stat.rice.edu/~dobelman/courses/texts/stylized.cont.2001.pdf), specifically that while some assets (bonds) approximate normality, equities and commodities exhibit excess kurtosis that represents material risk.

- **Why use a hybrid Normal/Student-t approach?**

    Forcing a Student-t distribution on a near-Gaussian asset (like a short-term government bond) introduces unnecessary parameter noise. Conversely, forcing a Normal distribution on a heavy-tailed asset (like Emerging Market Equities) underestimates the probability of localized crashes. This engine applies a statistical gate to choose the best fit per asset.


---

## 0. Notation and Inputs

---

- $K$: Number of assets.
- $n_k$: Number of historical observations for asset $k$.
- $\mu \in \mathbb{R}^K, \Sigma \in \mathbb{R}^{K \times K}$: Shrunk mean vector and covariance matrix (inputs from risk model).
- $\sigma_k = \sqrt{\Sigma_{kk}}$: Target volatility for asset $k$.
- $R$: Correlation matrix derived from $\Sigma$, where $R_{ij} = \Sigma_{ij}/(\sigma_i \sigma_j)$.
- $\widehat{\kappa}_k$: Sample excess kurtosis of asset $k$.

---

## 1. Marginal Selection: The Significance Gate

---

We classify each asset as **Normal** or **Student-t** based on whether its deviation from normality is distinguishable from sampling noise.

### 1.1 Estimating Significance

For each asset $k$, compute sample excess kurtosis $\widehat{\kappa}_k$. We compare this against the standard error of kurtosis under a Normal hypothesis.

$$
\text{SE}_k \approx \sqrt{\frac{24}{n_k}}
$$

Define a critical threshold:

$$
\kappa_{k,\text{crit}} = c_{\text{heavy}} \cdot \text{SE}_k
$$

(Typically $c_{\text{heavy}} = 2.0$, representing a roughly 95% confidence interval).

- **Why $\sqrt{24/n}$?**

    This is derived from the asymptotic variance of the sample kurtosis for a normally distributed variable. As noted in standard econometrics texts, observing a high kurtosis in a short sample is common even for Gaussian data. Using this SE ensures we do not over-fit "heavy tails" to what is essentially finite-sample noise.


### 1.2 The Decision Rule

The classification logic is:

| **Condition** | **Model** | **Justification** |
| --- | --- | --- |
| $\widehat{\kappa}_k \le \kappa_{k,\text{crit}}$ | **Normal** | The data does not provide strong evidence of heavy tails. We default to the simpler, lower-variance estimator (Normal). |
| $\widehat{\kappa}_k > \kappa_{k,\text{crit}}$ | **Student-t** | The excess kurtosis is statistically significant. We must model the tail thickness to capture downside risk accurately. |

- **Why treat negative excess kurtosis (Platykurtic) as Normal?**

    Financial risk modeling is generally concerned with the *underestimation* of risk. A Normal distribution has heavier tails than a platykurtic one. Modeling a platykurtic asset as Normal is slightly conservative but safe. Modeling it as "light-tailed" adds complexity with no risk-management benefit.


---

## 2. Marginal Parameterization

---

We must ensure that whether an asset is Normal or Student-t, its first two moments (Mean and Variance) match the risk model inputs $\mu$ and $\Sigma$.

### 2.1 Normal Marginals

For asset $k$ classified as Normal:

$$
X_k \sim \mathcal{N}(\mu_k, \Sigma_{kk})
$$

### 2.2 Student-t Marginals

For asset $k$ classified as Student-t, we model the returns as $X_k \sim t_{\nu_k}(\mu_k, s_k^2)$.

1. **Calibrate Degrees of Freedom ($\nu_k$)**

    Once an asset passes the significance gate, we treat the sample excess kurtosis $\widehat{\kappa}_k$ as the best unbiased estimate of the true tail heaviness.

    $$
    \kappa_{k,\text{eff}} = \max(\widehat{\kappa}_k, \kappa_{\min})
    $$

    *(where $\kappa_{\min} = 0.1$ acts as a numerical safety floor).*
    We map this effective kurtosis to degrees of freedom using the standard relation $\kappa = 6/(\nu-4)$:

    $$
    \nu_k = 4 + \frac{6}{\kappa_{k,\text{eff}}}
    $$

    We clip $\nu_k \in [5, 100]$ for numerical stability.

2. **Match Variance**

    In a Student-t distribution, the scale parameter $s_k^2$ is not equal to the variance. The variance is inflated by the heavy tails: $\text{Var} = s^2 \cdot \frac{\nu}{\nu-2}$.

    To ensure the generated variance matches the input $\Sigma_{kk}$, we must dampen the scale parameter:

    $$
    s_k = \sqrt{\Sigma_{kk}} \cdot \sqrt{\frac{\nu_k - 2}{\nu_k}}
    $$

- **Why is this variance adjustment necessary?**

    If we set the scale $s_k = \sigma_k$ directly, the resulting scenarios would have a variance of $\sigma_k^2 \cdot \frac{\nu}{\nu-2}$. For $\nu=5$, this would inflate variance by 66%, erroneously blowing up the risk estimates. The formula above ensures $\text{Var}(X_k) \equiv \Sigma_{kk}$.


---

## 3. The Dependence Structure: t-Copula

---

While marginals define individual asset behavior, the **t-Copula** defines how they move together. We separate dependence from marginals using Sklar's Theorem.

### 3.1 Copula Calibration

1. **Correlation:** We use the correlation matrix $R$ derived from the shrunk covariance $\Sigma$.
2. **Degrees of Freedom ($\nu_{\text{cop}}$):** This single parameter controls global tail dependence.
    - **Method:** We calculate a "pooled kurtosis" $\kappa^{\text{pool}}$ (e.g., the 70th percentile of asset kurtoses) and convert it to $\nu_{\text{cop}}$ using the same inversion formula as above.
    - **Result:** A lower $\nu_{\text{cop}}$ implies distinct assets are more likely to crash simultaneously than a Gaussian correlation would predict.

- **Why not use a Gaussian Copula?**

    A Gaussian copula has **zero asymptotic tail dependence** ([Embrechts et al., 2002](https://people.math.ethz.ch/~embrecht/ftp/copchapter.pdf)). In a Gaussian world, if Asset A crashes, the correlation with Asset B decreases in the limit. In the real world, correlations tend to spike to 1.0 during crashes. The t-Copula mathematically captures this "co-crash" probability.


---

## 4. Scenario Simulation Procedure

---

For each simulation path $i$ and time step $t$:

### 4.1 Generate Correlated Uniforms (The Copula)

We generate a vector $U_{i,t} \in [0,1]^K$ that captures the t-copula dependence.

1. Sample latent vector $Y \sim \mathcal{N}(0, R)$.
2. Sample scaling factor $W \sim \chi^2_{\nu_{\text{cop}}}$.
3. Construct multivariate t-vector $T$:

    $$
    T_{i,t} = \frac{Y}{\sqrt{W / \nu_{\text{cop}}}}
    $$

    *(Note: The scalar $W$ divides all assets simultaneously, creating the tail dependence).*

4. Transform to Uniform space using the **CDF of the standard t-distribution** ($F_{t, \nu}$):

    $$
    U_{i,t,k} = F_{t, \nu_{\text{cop}}}(T_{i,t,k})
    $$


### 4.2 Apply Marginal Inverse CDFs

We map the correlated uniforms $U$ to physical returns using the specific marginal distribution chosen for each asset.

- **For Normal Assets:**

    $$
    r_{i,t,k} = \mu_k + \sigma_k \cdot \Phi^{-1}(U_{i,t,k})
    $$

- **For Student-t Assets:**

    $$
    r_{i,t,k} = F^{-1}_{t, \nu_k, \mu_k, s_k^2}(U_{i,t,k})
    $$

    *(Where $F^{-1}$ accounts for the location $\mu_k$ and the adjusted scale $s_k$).*


---

## 5. Multi-Scenario Generation with Adaptive Convergence

---

Instead of fixing the simulation count $N$ arbitrarily, we employ an **iterative doubling scheme**. We continue generating scenarios until the lower-tail DCA terminal wealth estimate stabilizes. This ensures that the simulation noise is sufficiently low relative to the planning metric we care about.

### 5.1 Initialization

Set the initial batch size $N$ based on the tail significance level $\alpha$ (e.g., 0.95). We require a minimum of 500 effective observations in the tail to form a stable initial estimate.

$$
N_{\text{curr}} = \max\left(1000, \left\lceil \frac{500}{1-\alpha} \right\rceil\right)
$$

(For $\alpha=0.95$, this implies $N_{\text{start}} = 10,000$.)

### 5.2 Iterative Execution Loop

1. **Generate Scenarios:** Run the Adaptive Marginals & t-Copula engine to produce $N_{\text{curr}}$ paths.
2. **Compute Stability Metric:** For each scenario, compute terminal wealth under an equal-weight contribution policy:

    $$
    V_i = A_i + B_i^\top w_{\text{eq}}, \quad w_{\text{eq},k}=\frac{1}{K}
    $$

    Then calculate lower-tail wealth CVaR at confidence level $\alpha$ using:
    - The full terminal wealth sample ($V_{\text{full}}$ of size $N_{\text{curr}}$).
    - The first half of the terminal wealth sample ($V_{\text{half}}$ of size $N_{\text{curr}}/2$).
3. **Calculate Divergence:**

    $$
    \Delta_{\text{CVaR}} = | \operatorname{CVaR}_\alpha(V_{\text{full}}) - \operatorname{CVaR}_\alpha(V_{\text{half}}) |
    $$


### 5.3 Convergence Criterion

The simulation is deemed converged if the relative error falls below 1%:

$$
\Delta_{\text{CVaR}} \le 0.01 \cdot \max(1, |\operatorname{CVaR}_\alpha(V_{\text{full}})|)
$$

**Decision Rule:**

- **Pass:** Stop and use the full scenario set.
- **Fail:** If $N_{\text{curr}} < 100,000$, double the sample size ($N_{\text{curr}} \leftarrow 2 \cdot N_{\text{curr}}$) and repeat Step 1 (generating only the incremental scenarios needed).
- **Force Stop:** If $N_{\text{curr}} \ge 100,000$, stop and accept the result (warning flag raised).
- **Why use terminal-wealth CVaR for the convergence check?**

    CVaR is a **tail statistic**. Tail statistics are notoriously harder to estimate and converge much slower than central moments like Mean or Volatility ($N^{-1/2}$ convergence rate). Measuring it on DCA terminal wealth, rather than raw returns, ties convergence to the user's actual planning outcome: current holdings plus scheduled contributions. If the terminal-wealth CVaR has stabilized, we can be statistically more confident that the scenario set is stable enough for optimization.

- **Why compare "Full" vs. "Half"?**

    This is a computationally efficient proxy for calculating the standard error of the attribute. If doubling the sample size from $N/2$ to $N$ does not significantly change the result, the "law of diminishing returns" has set in, and the marginal gain of adding more computation is negligible compared to the precision required.
