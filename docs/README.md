# DCA Simulator Methodology

These notes explain the investment logic behind the DCA Simulator. They are written for business readers first: what the model is trying to protect against, why each risk control exists, and how the pieces fit together. Technical readers can use the formulas and implementation notes to connect the theory to the application.

The simulator is built around one practical question:

> Given current holdings, planned future contributions, and a target date, how should new contributions be allocated so the portfolio has a better balance of expected growth and downside resilience?

## Reading Order

1. [DCA Core Logic](theory/00-dca-core-logic.md) - the end-to-end workflow.
2. [Adaptive Winsorization](theory/01-adaptive-winsorization.md) - how obvious data glitches are handled without deleting real market stress.
3. [Robust Mean-Variance Shrinkage](theory/02-robust-mean-variance-shrinkage.md) - how stable return and covariance inputs are estimated.
4. [Stationary Block Bootstrap](theory/03-stationary-block-bootstrap.md) - short-horizon scenario generation.
5. [Adaptive Marginals and t-Copula](theory/04-adaptive-marginals-t-copula.md) - long-horizon scenario generation.
6. [Scenario-Based DCA Optimization](theory/05-scenario-based-dca-optimization.md) - how contribution weights are chosen.

## Method In One Page

The simulator starts with daily adjusted prices, maps them to monthly investment dates, and computes monthly log returns. It then cleans only the most suspicious idiosyncratic return spikes, estimates a robust mean and covariance model, generates many plausible market paths, and solves for contribution weights under diversification and tail-risk controls.

The model does not try to forecast one future path. It asks how each contribution policy behaves across many possible futures, including unfavorable ones. That makes the output better suited for planning than for short-term prediction.

## Output Frame

The app reports three allocation summaries:

- **Minimum Risk:** the contribution mix with the lowest simulated tail loss under the constraints.
- **Target Return:** the growth-oriented contribution mix, either using a mean-CVaR trade-off or a hard CVaR limit.
- **Benchmark:** a diversified baseline used for comparison and fallback.

These are contribution weights, not forced trades on existing holdings. The design is meant to steer the portfolio through future inflows while avoiding unnecessary selling.
