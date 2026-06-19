# Stationary Block Bootstrap Scenario Engine

---

## Purpose and Design Principles

---

This engine generates multi-asset monthly return paths for short Dollar Cost Averaging (DCA) horizons (up to 36 months) by resampling blocks of historical returns. Unlike parametric models (e.g., Monte Carlo assuming Normal/Log-Normal distributions), this approach uses the **Stationary Block Bootstrap** to preserve the complex dependency structures found in real markets.

The design targets three goals:

1. **Preserve Cross-Asset Structure:** Maintain exact empirical correlations and co-movements (e.g., stocks crashing together) without estimating a covariance matrix.
2. **Preserve Local Serial Dependence:** Capture "volatility clustering" (calm periods follow calm, turbulent follow turbulent) and market regimes (recessions, recoveries) that matter critically over 1-3 year horizons.
3. **Stationarity:** Unlike simple block bootstrapping, which can introduce artifacts at fixed join points, the Stationary Bootstrap uses random block lengths to ensure the resampled series remains statistically and asymptotically stationary.

- **Why bootstrap instead of a parametric model (e.g., Gaussian)?**

    Financial returns exhibit **"stylized facts"** that parametric models often miss: heavy tails, gain/loss asymmetry, and volatility clustering (see [Cont, 2001](https://www.stat.rice.edu/~dobelman/courses/texts/stylized.cont.2001.pdf)). Over a short horizon (1-3 years), the specific sequence of returns (e.g., a sharp 6-month drawdown followed by a recovery) drives the outcome more than the long-term average. A bootstrap directly samples these "market episodes" rather than approximating them.


---

## 0. Notation

---

- $K$: Number of assets.
- $T_{\text{total}}$: Total number of available monthly historical observations.
- $R_t \in \mathbb{R}^K$: Vector of cleaned, winsorized monthly log-returns at time $t$.
- $H$: Simulation horizon in months ($1 \le H \le 36$).
- $N$: Number of Monte Carlo scenarios to generate.
- $\mathcal{W}$: Index set of the bootstrap window (subset of $\{1, \dots, T_{\text{total}}\}$).
- $L$: Average block length (months).
- $p = 1/L$: Probability of starting a new block at any given step.

---

## 1. Bootstrap Window Construction

---

We restrict the resampling pool to recent history to ensure the simulated scenarios reflect relevant market regimes while retaining enough data for statistical diversity.

### 1.1 Determine effective window length

$$
T_{\text{window}} = \min(T_{\text{total}}, \max(120, 3H))
$$

- **Floor (120 months):** We require at least 10 years of history (subject to feasibility) to capture multiple volatility cycles.
- **Scale (3H):** We require at least $3 \times$ the simulation horizon (subject to feasibility) to ensure the bootstrap has enough unique "blocks" to shuffle.

### 1.2 Define window index set

The window uses the most recent $T_{\text{window}}$ observations:

$$
\mathcal{W} = \{ T_{\text{total}} - T_{\text{window}} + 1, \dots, T_{\text{total}} \}
$$

- **Why anchor to the most recent history?**

    Financial markets undergo structural changes (e.g., interest rate regimes, electronic trading adoption). Using data from 80 years ago may introduce irrelevant noise for a 3-year plan. A rolling window of ~10-20 years is a standard compromise, capturing the "current family" of market regimes.


---

## 2. Block Length and Break Probability

---

To preserve serial dependence (memory), we sample contiguous blocks of data. In the **Stationary Bootstrap** ([Politis & Romano, 1994](https://www.tandfonline.com/doi/abs/10.1080/01621459.1994.10476870)), the block length is not fixed but random, following a geometric distribution.

### 2.1 Set Average Block Length ($L$)

For a given horizon $H$, we define a heuristic average block length:

$$
L = \min(12, \max(3, \lfloor H/2 \rfloor))
$$

- **$H=12$ (1 year):** $L =6$ months.
- **$H=36$ (3 years):** $L=12$ months.
- **Why tie block length to the horizon ($L \approx H/2$)?**

    Standard statistical theory suggests smaller blocks ($H^{1/3}$) for optimal variance estimation. However, for a **Scenario Engine**, our goal is to preserve coherent "market episodes" (e.g., the dot-com crash or the 2008 crisis). Setting $L$ to a significant fraction of the horizon ensures we sample these meaningful narrative arcs intact, rather than chopping them into incoherent noise.


### 2.2 Compute Break Probability ($p$)

$$
p = \frac{1}{L}
$$

At every step of the simulation, a new block begins with probability $p$.

- **Why random block lengths?**

    Fixed block lengths (e.g., always 6 months) introduce artificial periodicity and "joins" at predictable intervals, which breaks stationarity. Random lengths smooth out these transition points, making the simulated time series statistically and asymptotically comparable to the original stationary process.


---

## 3. Stationary Block Bootstrap Algorithm

---

To generate a single scenario path $(R^*_1, \dots, R^*_H)$:

### 3.1 Initialize

1. Draw a starting index $s_1$ uniformly from $\mathcal{W}$.
2. Set simulation time $t=1$.

### 3.2 Iterate Path Generation

For each step $t$ from $1$ to $H$:

1. **Emit Return:**

    $$
    R^*_t = R_{s_t}
    $$

    (This copies the full $K$-dimensional vector, preserving cross-asset correlations).

2. Determine Next Index ($s_{t+1}$):

    Draw a Bernoulli variable $B_t \sim \text{Bernoulli}(p)$.

    - If $B_t = 1$ (New Block): Draw $s_{t+1}$ uniformly from $\mathcal{W}$.
    - If $B_t = 0$ (Continue Block): Set $s_{t+1} = s_t + 1$.
        - *Wrap-Around:* If $s_{t+1} > \max(\mathcal{W})$, reset $s_{t+1} = \min(\mathcal{W})$.
3.  Advance:

    $t \leftarrow t + 1$. Repeat until $t > H$.

- **How does this preserve "Crash Correlations"?**

    By resampling the vector $R_t$ as a unit, we implicitly preserve the correlation structure *at that specific point in history*. If stocks and bonds crashed simultaneously in March 2020, and the bootstrap samples that month, the simulated portfolio will reflect that simultaneous loss. This captures "tail dependence" that simple correlation matrices miss.


---

## 4. Multi-Scenario Generation with Adaptive Convergence

---

Instead of fixing the simulation count $N$ arbitrarily, we employ an **iterative doubling scheme**. We continue generating scenarios until the lower-tail DCA terminal wealth estimate stabilizes. This ensures that the simulation noise is sufficiently low relative to the planning metric we care about.

### 4.1 Initialization

Set the initial batch size $N$ based on the tail significance level $\alpha$ (e.g., 0.95). We require a minimum of 500 effective observations in the tail to form a stable initial estimate.

$$
N_{\text{curr}} = \max\left(1000, \left\lceil \frac{500}{1-\alpha} \right\rceil\right)
$$

(For $\alpha=0.95$, this implies $N_{\text{start}} = 10,000$.)

### 4.2 Iterative Execution Loop

1. **Generate Scenarios:** Run the Stationary Block Bootstrap to produce $N_{\text{curr}}$ paths.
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


### 4.3 Convergence Criterion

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
