# Scenario-Based DCA Optimization with Diversification Controls

---

## Purpose and Design Principles

---

This component calculates the optimal **contribution allocation vector** ($w$) for Dollar-Cost Averaging (DCA). It moves beyond static asset allocation by using a **Receding Horizon Control** framework to optimize future cash flows against simulated market paths.

The design relies on four core pillars:

1. **Convex Downside Risk:** Uses **Conditional Value-at-Risk (CVaR)** as the primary risk measure to handle fat-tailed distributions while maintaining convexity (global optimality).
2. **Linearized DCA Dynamics:** Maps path-dependent returns into a scalar terminal wealth formulation that is **affine in contribution weights**, allowing for efficient convex conic optimization.
3. **Explicit Diversification:** Enforces "true" diversification through **Herfindahl-Hirschman (HHI)** constraints by default, with optional **Entropy regularization**, preventing the "corner solutions" typical of standard optimizers.
4. **Implicit Rebalancing:** Uses new cash flows to correct portfolio drift (steering via inflows) rather than selling existing assets, thereby minimizing tax events and transaction costs.

- **Why optimize flows ($w$) instead of total holdings?**

    Standard Markowitz optimization solves for an optimal *state* (e.g., "hold 60% equities"). Achieving this state usually requires selling out-weighted assets to buy under-weighted ones (rebalancing). In taxable accounts or accumulation-focused mandates, selling triggers tax events and transaction costs. By optimizing only the *flow* ($w$), we steer the portfolio toward the optimal state gradually without destructive friction.


---

## 0. Notation and Parameters

---

### 0.1 Core Notation

- $i \in \{1,\dots,N\}$: Scenario index (Monte Carlo path).
- $k \in \{1,\dots,K\}$: Asset index.
- $t \in \{1,\dots,T\}$: Time step index (e.g., months projected forward).
- $r_{i,k,t}$: Simulated **log return** of asset $k$ at time $t$ in scenario $i$.
- $c_t$: Exogenous cash contribution scheduled for time $t$.
- $h_{0,k}$: Current (initial) dollar value of holdings in asset $k$.
- $w \in \mathbb{R}^K$: Contribution allocation vector.

### 0.2 The Decision Variable

We optimize the vector $w$:

$$
w = [w_1, \dots, w_K]^\top
$$

Subject to feasibility:

$$
\sum_{k=1}^K w_k = 1, \quad w_k \ge 0
$$

(Optional user constraints $w_k \in [w_k^{\min}, w_k^{\max}]$ may apply).

---

## 1. The DCA Forward Model (Log-Space)

---

To apply convex optimization, we must map the path-dependent log-return simulations into a scalar outcome that is **affine (linear) in $w$**.

### 1.1 Cumulative Log-Growth

Define the **Growth Factor** for asset $k$, scenario $i$, from contribution time $t$ to horizon $T$:

$$
G_{i,k,t\to T} = \exp\left( \sum_{u=t}^{T} r_{i,k,u} \right)
$$

### 1.2 Terminal Wealth Decomposition

The terminal wealth $W_i(w)$ is the sum of **Legacy Growth** (fixed) and **New Contribution Growth** (variable).

$$
W_i(w) = \underbrace{\sum_{k=1}^K h_{0,k} \cdot G_{i,k,1\to T}}_{\text{Legacy component } A_i} + \underbrace{\sum_{t=1}^T c_t \sum_{k=1}^K w_k \cdot G_{i,k,t\to T}}_{\text{New-flow component depending on } w}
$$

By swapping the summation order, we isolate $w_k$ to prove linearity:

$$
W_i(w) = A_i + \sum_{k=1}^K w_k \cdot B_{i,k}
$$

Where the coefficients are pre-calculated during the simulation step:

- **Legacy Component ($A_i$):** The future value of current holdings (independent of $w$).
- **Contribution Potential ($B_{i,k}=\sum_{t=1}^T c_t \cdot G_{i,k,t\to T}$):** The future value of investing the scheduled cash stream entirely into asset $k$.

- **Why is this decomposition critical?**

    Monte Carlo simulations usually result in non-linear or non-convex optimization surfaces. However, by decomposing wealth into a constant $A_i$ and a coefficient $B_{i,k}$, we render the terminal wealth **linear with respect to the decision variable $w$**. This allows us to use convex solvers, which are faster and more robust than non-linear heuristics.


---

## 2. Risk Formulation (CVaR)

---

We define the loss function $L_i(w)$ as the negative of terminal wealth ($L_i(w) = -W_i(w)$). We utilize **Conditional Value-at-Risk (CVaR)** (also known as Expected Shortfall) at confidence level $\alpha$.

### 2.1 Rockafellar-Uryasev (RU) Representation

To optimize CVaR efficiently, we use the auxiliary formulation from [Rockafellar & Uryasev (2000)](https://sites.math.washington.edu/~rtr/papers/rtr179-CVaR1.pdf):

$$
\text{CVaR}_\alpha(w) = \min_{z} \left\{ z + \frac{1}{(1-\alpha)N} \sum_{i=1}^N \max\bigl(0, L_i(w) - z\bigr) \right\}
$$

This is implemented via auxiliary variables $u_i$ to ensure convexity:

$$
\text{CVaR}_\alpha(w) = \min_{z,u} \left\{ z + \frac{1}{(1-\alpha)N} \sum_{i=1}^N u_i \right\}\quad\text{s.t. } \quad u_i \ge L_i(w) - z, \quad u_i \ge 0 \quad \forall i
$$

- **Why CVaR instead of Variance or VaR?**
    1. **Fat Tails:** Financial returns are leptokurtic (prone to outliers). Variance assumes normality and underestimates crash risk. CVaR explicitly measures the *magnitude* of losses in the tail.
    2. **Convexity:** Unlike Value-at-Risk (VaR), which is non-convex and difficult to optimize, CVaR is convex. This guarantees that the solver finds the **global optimum** rather than getting stuck in a local minimum.
    3. **Coherence:** VaR is not sub-additive (diversification can theoretically increase VaR). CVaR is a coherent risk measure, meaning it strictly rewards diversification.
- **Why Rockafellar-Uryasev?**

    The formulation by Rockafellar & Uryasev allows us to optimize CVaR using convex conic solvers. This guarantees a global optimum and computational efficiency, avoiding the instability of non-convex heuristic searches often required for other tail-risk measures.


---

## 3. Diversification Engine: HHI & Entropy

---

We employ two mechanisms to prevent "estimation error maximization" (where the optimizer bets everything on the asset with the luckiest historical path).

### 3.1 HHI Constraint (Hard Cap)

We define the **Effective Number of Assets** ($N_{\text{eff}}$) via the inverse Herfindahl-Hirschman Index:

$$
N_{\text{eff}}(w) = \frac{1}{\sum_{k=1}^K w_k^2}
$$

We enforce a minimum diversification floor $N_{\text{eff}}^{\min}$:

$$
\sum_{k=1}^K w_k^2 \le \frac{1}{N_{\text{eff}}^{\min}}
$$

We let $N_{\text{eff}}^{\min} = \min(\max(3, \lceil K/2 \rceil), K)$ by default. This ensures the portfolio is never dominated by fewer than 3 assets (or half the universe), enforcing a robust "floor" for diversification.

- **Why HHI?**

    HHI provides a **global, continuous measure** of concentration. Many different weight patterns can satisfy the same HHI constraint, allowing the optimizer flexibility to choose among diversified allocations rather than being forced into hard per-asset caps. In practice, HHI-based constraints are often used to measure or enforce diversification because they are simple and interpretable.


### 3.2 Entropy Regularization (Soft Tilt)

We define portfolio entropy as:

$$
S(w) = - \sum_{k=1}^K w_k \ln(w_k)
$$

We add/subtract $\tau S(w)$ from the maximization/minimization objective. Since $S(w)$ is concave and $-S(w)$ is convex, it preserves the convexity of the overall optimization problem.

By default, the app sets $\tau=0$ and relies on the hard HHI constraint. If entropy regularization is enabled, $\tau$ can be set to a small positive value such as 0.01.

Because entropy is dimensionless, the implementation normalizes wealth by the total capital base inside the optimizer before applying $\tau$. This keeps $\tau=0.01$ interpretable as a light 1% regularizer rather than a raw-dollar penalty.

Enabling entropy changes the problem from a second-order cone program to an exponential-cone problem, so it may require solvers such as SCS or CLARABEL rather than ECOS.

- **Why $\tau=0.01$?**

    This parameter serves as a **regularizer** or "tie-breaker." It should be small enough that it does not distort the primary Risk/Return objective, but large enough to gently nudge the solver away from perfect concentration when assets have near-identical metrics. On normalized wealth, a value of 0.01 (1%) imposes a negligible penalty on returns but improves uniqueness in the solution.

- **Why Entropy?**

    Standard optimization assumes the input data (simulations) are perfect. In reality, they contain noise. Entropy acts as a **shrinkage estimator**, pulling the weights toward a balanced ($1/K$) portfolio when the signal-to-noise ratio is low. [Bera & Park (2008)](https://www.sciencedirect.com/science/article/abs/pii/S037842660700204X) demonstrate that this approach yields superior out-of-sample performance by reducing overfitting to specific historical winners.


---

## 4. Optimization Workflows

---

The system performs two optimization passes and reports a diversified benchmark to frame the decision space for the user.

### 4.0 The Common Feasibility Set ($\Omega$)

All optimization workflows described below operate subject to a shared set of constraints, denoted as $\Omega$. This ensures every solution is physically executable, diversified, and consistent with the Rockafellar-Uryasev framework. A solution $(w, z, u)$ is feasible if and only if:

$$
\begin{aligned}
\text{Allocation:} & \quad \sum_{k=1}^K w_k = 1, \quad w_k \ge 0 \\
\text{Diversification:} & \quad \sum_{k=1}^K w_k^2 \le \frac{1}{N_{\text{eff}}^{\min}} \\
\text{RU Auxiliary:} & \quad u_i \ge -W_i(w) - z, \quad u_i \ge 0 \quad \forall i
\end{aligned}
$$

(Optional user constraints $w_k \in [w_k^{\min}, w_k^{\max}]$ may apply).

### 4.1 Global Minimum Risk (The "Anchor")

*Always executed.* Finds the safest possible allocation of new contributions.

$$
\min_{w,z,u \in \Omega} \quad z + \frac{1}{(1-\alpha)N}\sum_{i=1}^N u_i - \tau S(w)
$$

### 4.2 The Target Portfolio

- **Option A: Mean-CVaR Trade-off (Default)**

    Balances Expected Wealth against Tail Risk using risk aversion parameter $\gamma$.

    $$
    \max_{w,z,u \in \Omega} \quad \underbrace{\frac{1}{N}\sum_{i=1}^N W_i(w)}_{\text{Expected Wealth}} - \gamma \cdot \underbrace{\left( z + \frac{1}{(1-\alpha)N}\sum_{i=1}^N u_i \right)}_{\text{Tail Risk (CVaR)}} + \tau S(w)
    $$

    - **Why $\gamma = 2.0$ (Risk Aversion)?**

        This parameter aligns with [**Prospect Theory** (Kahneman & Tversky, 1979)](https://www.jstor.org/stable/1914185), which suggests that the psychological impact of losses is roughly twice that of equivalent gains ("Loss Aversion"). A value of $\gamma=2.0$ forces the optimizer to demand two dollars of expected upside for every one dollar of additional tail risk incurred. Mathematically, this creates a portfolio resilient to drawdowns, acknowledging that a 50% loss requires a 100% gain to recover.

- **Option B: Max Wealth under Tail-Wealth Constraint**

    Maximizes wealth subject to a hard user risk limit. The user-facing input is a maximum acceptable tail-loss ratio, which the system converts into a minimum acceptable tail-wealth threshold:

    $$
    W_{\text{tail limit}} = \text{capital base}\cdot(1-\text{CVaR limit ratio})
    $$

    $$
    \begin{aligned}
    \max_{w,z,u \in \Omega} \quad & \frac{1}{N}\sum_{i=1}^N W_i(w) + \tau S(w) \\
    \text{s.t.} \quad & z + \frac{1}{(1-\alpha)N}\sum_{i=1}^N u_i \le -W_{\text{tail limit}}
    \end{aligned}
    $$

Current implementation note: the app reports whether each allocation's tail-wealth CVaR satisfies this threshold, making the risk limit easier to interpret in wealth terms.

### 4.3 Benchmark Allocation

The benchmark is a diversified feasible allocation used for comparison and fallback. It is constructed under the same user weight limits and HHI diversification rule, so the optimized portfolios can be compared against an executable baseline rather than an unconstrained naive allocation.


---

## 5. Execution Strategy: Receding Horizon

---

### 5.1 Dynamic Update Cycle

Although the optimization horizon $T$ may span years (e.g., 5 years), we employ a **Receding Horizon** (or Model Predictive Control) strategy:

1. **Solve:** Calculate optimal $w^*$ for the full horizon $T$.
2. **Execute:** Apply $w^*$ only for the immediate period (e.g., next 3 months).
3. **Loop:** After 3 months, update $h_{0,k}$ with realized market prices and re-run the simulation.

Current implementation note: the app solves one requested horizon at a time. The receding-horizon loop is the recommended operating procedure for repeated use, not an automated scheduler inside the current application.

### 5.2 The "No-Sell" Logic

Because $A_i$ (Legacy) is fixed in the optimization, the solver treats existing holdings as a boundary condition.

- If $A_i$ is too risky, the solver allocates $w$ to "hedge" assets.
- If $A_i$ is too conservative, the solver allocates $w$ to aggressive assets.

This achieves **portfolio rebalancing exclusively through inflows**, avoiding the tax drag and transaction costs associated with selling assets to rebalance.

### 5.3 Integrity Checks

1. **Concentration Integrity**

    We verify that the solver actually respected the HHI constraint (accounting for numerical precision float errors).

    $$
    \sum_{k=1}^K (w_k^*)^2 \le \frac{1}{N_{\text{eff}}^{\min}} + \epsilon
    $$

    - **What is a reasonable default for $\epsilon$?**

        A standard choice for $\epsilon$ in convex optimization is $10^{-6}$ or $10^{-7}$. This reflects the machine precision typically achieved by modern solvers (which use double-precision floating-point numbers, offering about 15 decimal digits of accuracy). A value of $\epsilon = 10^{-6}$ provides a robust balance: it is small enough to ensure the constraint is effectively met, but large enough to pass solutions that are technically slightly infeasible due to numerical error near the boundary.

2. **Check 2: Solvency Integrity**

    We compare the risk of the optimized portfolio against the diversified benchmark allocation.

    $$
    \text{CVaR}(w^*) \le \text{CVaR}(w_{\text{bench}})
    $$


If either check fails, the ideal protocol is to re-run the optimization with increased computational precision (e.g., lower tolerance parameters for the solver) and an increased maximum iteration count (e.g., max iterations $\times 2$).

Current implementation note: the app uses installed-solver fallback and benchmark fallback with explicit warnings. It reports the **Minimum Risk**, **Target Return**, and **Benchmark** allocation summaries so users can see both optimized results and the diversified fallback reference.
