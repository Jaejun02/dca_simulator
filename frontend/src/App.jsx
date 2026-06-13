import {
  AlertTriangle,
  ArrowLeft,
  CircleHelp,
  ClipboardList,
  Pencil,
  Play,
  Plus,
  RefreshCw,
  SlidersHorizontal,
  Trash2,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";

const API_BASE = import.meta.env.VITE_API_BASE ?? "";

const fallbackDefaults = {
  tickers: ["SPY", "AGG", "IEF", "TIP", "BNDX", "VNQ", "TQQQ"],
  market_factor: "VTI",
  investment_date_rule: "business_month_start",
  investment_date: null,
  date_mapping_policy: "nearest",
  cvar_alpha: 0.95,
  cvar_limit_ratio: null,
  start_date: todayIso(),
  objective_date: addYearsIso(todayIso(), 15),
  initial_holdings: { SPY: 10000, AGG: 5000, VNQ: 2000 },
  cadence: 1,
  per_cadence_contribution: 1000,
  minimum_weights: null,
  maximum_weights: null,
  min_effective_assets: null,
  entropy_tau: 0,
  cvar_gamma: 2,
  random_seed: 42,
  solver: "CLARABEL",
};

const moneyFormatter = new Intl.NumberFormat("en-US", {
  style: "currency",
  currency: "USD",
  maximumFractionDigits: 0,
});

const preciseMoneyFormatter = new Intl.NumberFormat("en-US", {
  style: "currency",
  currency: "USD",
  maximumFractionDigits: 2,
});

function App() {
  const [form, setForm] = useState(defaultsToForm(fallbackDefaults));
  const [page, setPage] = useState("input");
  const [run, setRun] = useState(null);
  const [loadingDefaults, setLoadingDefaults] = useState(true);
  const [submitError, setSubmitError] = useState("");

  useEffect(() => {
    let mounted = true;
    fetch(`${API_BASE}/api/defaults`)
      .then((response) => (response.ok ? response.json() : fallbackDefaults))
      .then((defaults) => {
        if (mounted) setForm(defaultsToForm(defaults));
      })
      .catch(() => {
        if (mounted) setForm(defaultsToForm(fallbackDefaults));
      })
      .finally(() => {
        if (mounted) setLoadingDefaults(false);
      });
    return () => {
      mounted = false;
    };
  }, []);

  useEffect(() => {
    if (!run?.run_id || ["completed", "failed"].includes(run.status)) return undefined;
    const timer = window.setInterval(async () => {
      try {
        const response = await fetch(`${API_BASE}/api/runs/${run.run_id}`);
        if (response.ok) setRun(await response.json());
      } catch {
        // Keep the last status visible; the next poll can recover.
      }
    }, 1400);
    return () => window.clearInterval(timer);
  }, [run?.run_id, run?.status]);

  async function submitRun(event) {
    event.preventDefault();
    setSubmitError("");
    let payload;
    try {
      payload = formToPayload(form);
    } catch (error) {
      setSubmitError(error.message);
      return;
    }
    try {
      const response = await fetch(`${API_BASE}/api/runs`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const body = await response.json();
      if (!response.ok) {
        setSubmitError(validationMessage(body));
        return;
      }
      setRun({ ...body, input: payload, message: "Run queued." });
      setPage("result");
    } catch (error) {
      setSubmitError(`Unable to start run: ${error.message}`);
    }
  }

  function editInput(input = run?.input) {
    if (input) setForm(defaultsToForm(input));
    setPage("input");
  }

  return (
    <main className="app-shell">
      <TopBar page={page} onBack={() => setPage("input")} />
      {page === "input" ? (
        <InputPage
          form={form}
          setForm={setForm}
          onSubmit={submitRun}
          loadingDefaults={loadingDefaults}
          submitError={submitError}
        />
      ) : (
        <ResultPage run={run} onEdit={() => editInput()} />
      )}
    </main>
  );
}

function TopBar({ page, onBack }) {
  return (
    <header className="top-bar">
      <div>
        <h1>DCA Simulator</h1>
        <p>Contribution optimizer for long-horizon portfolio funding</p>
      </div>
      {page === "result" && (
        <button className="ghost-button" type="button" onClick={onBack}>
          <ArrowLeft size={18} />
          Input
        </button>
      )}
    </header>
  );
}

function InputPage({ form, setForm, onSubmit, loadingDefaults, submitError }) {
  const [showAdvancedRisk, setShowAdvancedRisk] = useState(false);
  const horizon = useMemo(() => estimateHorizon(form.start_date, form.objective_date), [form.start_date, form.objective_date]);
  const assetCount = form.portfolioRows.filter((row) => row.ticker.trim()).length;

  return (
    <form className="page-grid" onSubmit={onSubmit}>
      <div className="input-main">
        {submitError && (
          <div className="error-banner form-error-banner" role="alert">
            <AlertTriangle size={18} />
            <span>{submitError}</span>
          </div>
        )}
        <section className="panel form-section portfolio-section">
          <div className="panel-heading split-heading">
            <div>
              <div className="heading-row">
                <ClipboardList size={20} />
                <h2>Portfolio</h2>
              </div>
              <p>Assets, existing holdings, and optional hard weight limits.</p>
            </div>
            {loadingDefaults && <span className="muted">Loading defaults...</span>}
          </div>
          <PortfolioTable rows={form.portfolioRows} setForm={setForm} />
        </section>

        <section className="panel form-section">
          <div className="panel-heading">
            <h2>Schedule</h2>
          </div>
          <div className="field-row">
            <Field label="Start date" helper="First date of the forward DCA plan. Defaults to today.">
              <input type="date" value={form.start_date} onChange={(event) => setFormField(setForm, "start_date", event.target.value)} />
            </Field>
            <Field label="Objective date" helper="End date used to calculate the simulation horizon. Defaults to 15 years from today.">
              <input type="date" value={form.objective_date} onChange={(event) => setFormField(setForm, "objective_date", event.target.value)} />
            </Field>
          </div>
          <div className="field-row">
            <Field label="Cadence" helper="How often a contribution is made.">
              <select value={form.cadence} onChange={(event) => setFormField(setForm, "cadence", event.target.value)}>
                <option value="1">Monthly</option>
                <option value="2">Every 2 months</option>
                <option value="3">Quarterly</option>
              </select>
            </Field>
            <Field label="Contribution" helper="Dollar amount invested at each cadence event.">
              <input
                type="number"
                min="1"
                step="1"
                value={form.per_cadence_contribution}
                onChange={(event) => setFormField(setForm, "per_cadence_contribution", event.target.value)}
              />
            </Field>
          </div>
        </section>

        <section className="panel form-section">
          <div className="panel-heading">
            <h2>Market Data</h2>
          </div>
          <div className="field-row">
            <Field label="Market factor" helper="Broad market ticker used to preserve systemic stress months during cleaning.">
              <input value={form.market_factor} onChange={(event) => setFormField(setForm, "market_factor", event.target.value)} />
            </Field>
            <Field label="Contribution date" helper="Monthly date rule used to sample historical prices into monthly returns.">
              <select value={form.investment_date_rule} onChange={(event) => setFormField(setForm, "investment_date_rule", event.target.value)}>
                <option value="business_month_start">Business month start</option>
                <option value="business_month_end">Business month end</option>
                <option value="date">Fixed date</option>
              </select>
            </Field>
          </div>
          <div className="field-row">
            {form.investment_date_rule === "date" && (
              <Field label="Day" helper="Calendar day from 1 to 31; month ends are clipped automatically.">
                <input
                  type="number"
                  min="1"
                  max="31"
                  value={form.investment_date ?? ""}
                  onChange={(event) => setFormField(setForm, "investment_date", event.target.value)}
                />
              </Field>
            )}
            <Field label="Mapping policy" helper="How the chosen contribution date maps to nearby trading days within a 4-day tolerance.">
              <select value={form.date_mapping_policy} onChange={(event) => setFormField(setForm, "date_mapping_policy", event.target.value)}>
                <option value="nearest">Nearest</option>
                <option value="previous">Previous</option>
                <option value="next">Next</option>
              </select>
            </Field>
          </div>
        </section>

        <section className="panel form-section">
          <div className="panel-heading split-heading">
            <div>
              <div className="heading-row">
                <SlidersHorizontal size={20} />
                <h2>Risk Controls</h2>
              </div>
              <p>Tail-risk settings used by the optimizer.</p>
            </div>
          </div>
          <div className="field-row">
            <Field label="CVaR alpha" helper="Tail confidence level. Higher values focus the optimizer on rarer downside paths.">
              <input type="number" min="0.8" max="0.99" step="0.01" value={form.cvar_alpha} onChange={(event) => setFormField(setForm, "cvar_alpha", event.target.value)} />
            </Field>
            <Field label="Max tail loss" helper="Optional CVaR loss cap. Enter 0.15 for a maximum 15% tail loss; leave blank for the mean-CVaR trade-off.">
              <input
                type="number"
                min="0.01"
                max="0.99"
                step="0.01"
                value={form.cvar_limit_ratio ?? ""}
                onChange={(event) => setFormField(setForm, "cvar_limit_ratio", event.target.value)}
                placeholder="blank"
              />
            </Field>
          </div>
          <button className="link-button" type="button" onClick={() => setShowAdvancedRisk((value) => !value)}>
            {showAdvancedRisk ? "Hide" : "Show"} advanced risk controls
          </button>
          {showAdvancedRisk && (
            <div className="advanced-grid">
              <Field label="Loss aversion" helper="Gamma in the target-return objective. The documented default is 2.0.">
                <input type="number" min="0.1" step="0.1" value={form.cvar_gamma} onChange={(event) => setFormField(setForm, "cvar_gamma", event.target.value)} />
              </Field>
              <Field label="Entropy tau" helper="Optional diversification regularizer. The documented default is 0.">
                <input type="number" min="0" max="0.05" step="0.001" value={form.entropy_tau} onChange={(event) => setFormField(setForm, "entropy_tau", event.target.value)} />
              </Field>
              <Field label="Minimum effective assets" helper="Blank uses the automatic HHI floor. Lower values allow more concentration; higher values force broader contribution weights.">
                <input
                  type="number"
                  min="1"
                  max={assetCount || 1}
                  step="1"
                  value={form.min_effective_assets ?? ""}
                  onChange={(event) => setFormField(setForm, "min_effective_assets", event.target.value)}
                  placeholder="Auto"
                />
              </Field>
              <Field label="Solver" helper="Preferred CVXPY solver. The backend falls back to compatible solvers when needed.">
                <select value={form.solver} onChange={(event) => setFormField(setForm, "solver", event.target.value)}>
                  <option value="CLARABEL">CLARABEL</option>
                  <option value="ECOS">ECOS</option>
                  <option value="SCS">SCS</option>
                </select>
              </Field>
              <Field label="Random seed" helper="Controls scenario reproducibility for repeated runs.">
                <input type="number" value={form.random_seed} onChange={(event) => setFormField(setForm, "random_seed", event.target.value)} />
              </Field>
            </div>
          )}
        </section>
      </div>

      <aside className="panel summary-panel">
        <div className="metric-block">
          <span>Assets</span>
          <strong>{assetCount}</strong>
        </div>
        <div className="metric-block">
          <span>Horizon</span>
          <strong>{Number.isFinite(horizon) ? `${horizon} months` : "Check dates"}</strong>
        </div>
        <div className="metric-block">
          <span>Scenario engine</span>
          <strong>{Number.isFinite(horizon) && horizon <= 36 ? "Bootstrap" : "t-Copula"}</strong>
        </div>
        <div className="metric-block">
          <span>Contribution</span>
          <strong>{moneyFormatter.format(Number(form.per_cadence_contribution || 0))}</strong>
        </div>
        <div className="metric-block">
          <span>Diversification</span>
          <strong>{diversificationSummary(form.min_effective_assets)}</strong>
        </div>
        <button className="primary-button" type="submit">
          <Play size={18} />
          Run Simulation
        </button>
      </aside>
    </form>
  );
}

function PortfolioTable({ rows, setForm }) {
  return (
    <div className="portfolio-table-wrap">
      <div className="portfolio-table">
        <div className="portfolio-head">
          <span>Ticker</span>
          <span>Initial holding</span>
          <span>Min weight</span>
          <span>Max weight</span>
          <span />
        </div>
        {rows.map((row) => (
          <div className="portfolio-row" key={row.id}>
            <input aria-label="Ticker" value={row.ticker} onChange={(event) => setPortfolioRow(setForm, row.id, "ticker", event.target.value)} />
            <input aria-label="Initial holding" type="number" min="0" step="1" value={row.holding} onChange={(event) => setPortfolioRow(setForm, row.id, "holding", event.target.value)} />
            <input aria-label="Minimum weight" type="number" min="0" max="1" step="0.01" value={row.minWeight} onChange={(event) => setPortfolioRow(setForm, row.id, "minWeight", event.target.value)} />
            <input aria-label="Maximum weight" type="number" min="0" max="1" step="0.01" value={row.maxWeight} onChange={(event) => setPortfolioRow(setForm, row.id, "maxWeight", event.target.value)} />
            <button className="icon-button" type="button" title="Remove asset" onClick={() => removePortfolioRow(setForm, row.id)} disabled={rows.length <= 1}>
              <Trash2 size={16} />
            </button>
          </div>
        ))}
      </div>
      <button className="ghost-button add-asset-button" type="button" onClick={() => addPortfolioRow(setForm)}>
        <Plus size={16} />
        Add asset
      </button>
    </div>
  );
}

function ResultPage({ run, onEdit }) {
  if (!run) {
    return (
      <section className="panel empty-result">
        <p>No run selected.</p>
        <button className="ghost-button" type="button" onClick={onEdit}>
          <ArrowLeft size={18} />
          Input
        </button>
      </section>
    );
  }
  const completed = run.status === "completed" && run.result;
  const failed = run.status === "failed";

  return (
    <div className="result-layout">
      <section className="panel result-main">
        <div className="result-status">
          <div>
            <span className={`status-pill ${run.status}`}>{run.status}</span>
            <h2>{completed ? "Allocation Results" : failed ? "Run Failed" : "Processing Results"}</h2>
            <p>{run.message}</p>
          </div>
          {!completed && !failed && <RefreshCw className="spin" size={28} />}
        </div>

        {failed && (
          <div className="error-banner">
            <AlertTriangle size={18} />
            {run.error || "The backend could not complete this run."}
          </div>
        )}

        {completed && (
          <>
            <DiagnosticsGrid diagnostics={run.result.diagnostics} />
            <Warnings warnings={run.result.warnings} />
            <div className="allocation-grid">
              {run.result.optimizations.map((optimization) => (
                <AllocationCard key={optimization.key} optimization={optimization} />
              ))}
            </div>
          </>
        )}
      </section>

      <aside className="panel review-panel">
        <div className="review-heading">
          <h2>Input Review</h2>
          <button className="ghost-button" type="button" onClick={onEdit}>
            <Pencil size={16} />
            Edit
          </button>
        </div>
        <InputReview input={run.input || run.result?.input} />
      </aside>
    </div>
  );
}

function DiagnosticsGrid({ diagnostics }) {
  const items = [
    ["Horizon", `${diagnostics.horizon_months} months`],
    ["History", `${diagnostics.data_months} monthly returns`],
    ["Engine", diagnostics.scenario_engine.replace("_", " ")],
    ["Scenarios", diagnostics.scenario_count.toLocaleString()],
    ["Converged", diagnostics.scenario_converged ? "Yes" : "Max reached"],
    ["Diversification", `HHI ${diagnostics.min_effective_assets}+ assets`],
    ["Covariance shrink", formatPct(diagnostics.covariance_shrinkage)],
    ["Mean shrink", formatPct(diagnostics.mean_shrinkage_ratio)],
  ];
  return (
    <div className="diagnostics-grid">
      {items.map(([label, value]) => (
        <div className="diagnostic" key={label}>
          <span>{label}</span>
          <strong>{value}</strong>
        </div>
      ))}
    </div>
  );
}

function Warnings({ warnings }) {
  if (!warnings?.length) return null;
  return (
    <section className="warning-panel" aria-label="Run warnings">
      <div className="warning-heading">
        <div>
          <AlertTriangle size={16} />
          <strong>Warnings</strong>
        </div>
        <span>{warnings.length}</span>
      </div>
      <div className="warning-scroll">
        {warnings.map((warning) => (
          <div className="warning-item" key={warning}>
            <AlertTriangle size={16} />
            <span>{warning}</span>
          </div>
        ))}
      </div>
    </section>
  );
}

function AllocationCard({ optimization }) {
  return (
    <article className="allocation-card">
      <div className="allocation-heading">
        <div>
          <h3>{optimization.label}</h3>
          <p>
            {optimization.status || "summary"} {optimization.solver_used ? `via ${optimization.solver_used}` : ""}
          </p>
        </div>
        <div className="allocation-badges">
          <CvarLimitBadge optimization={optimization} />
          <span
            className="effective-assets"
            tabIndex="0"
            title="Effective assets is 1 divided by HHI. Higher values mean the allocation is spread more evenly; for example, 4.00 eff. behaves like four equally weighted assets."
          >
            {optimization.effective_assets.toFixed(2)} eff.
            <CircleHelp size={13} />
          </span>
        </div>
      </div>
      <div className="stat-strip">
        <Stat label="Mean wealth" value={moneyFormatter.format(optimization.stats.mean_terminal_wealth)} />
        <Stat label="Worst-tail wealth" value={moneyFormatter.format(optimization.stats.tail_wealth_cvar)} />
        <Stat label="5th pct." value={moneyFormatter.format(optimization.stats.p05_terminal_wealth)} />
      </div>
      <div className="bars">
        {optimization.allocations.map((item) => (
          <div className="bar-row" key={item.ticker}>
            <span>{item.ticker}</span>
            <div className="bar-track">
              <div className="bar-fill" style={{ width: allocationBarWidth(item.weight) }} />
            </div>
            <strong>{formatPct(item.weight)}</strong>
            <em>{preciseMoneyFormatter.format(item.contribution_amount)}</em>
          </div>
        ))}
      </div>
    </article>
  );
}

function CvarLimitBadge({ optimization }) {
  if (optimization.cvar_limit_satisfied == null) return null;
  const met = Boolean(optimization.cvar_limit_satisfied);
  const limit = optimization.cvar_limit_tail_wealth;
  const title = Number.isFinite(limit)
    ? `Required worst-tail wealth: ${moneyFormatter.format(limit)}`
    : "Requested CVaR limit status";
  return (
    <span className={`cvar-badge ${met ? "met" : "not-met"}`} title={title}>
      {met ? "CVaR limit met" : "CVaR limit not met"}
    </span>
  );
}

function InputReview({ input }) {
  if (!input) return <p className="muted">Input is unavailable.</p>;
  return (
    <dl className="review-list">
      <div>
        <dt>Tickers</dt>
        <dd>{input.tickers.join(", ")}</dd>
      </div>
      <div>
        <dt>Market factor</dt>
        <dd>{input.market_factor}</dd>
      </div>
      <div>
        <dt>Dates</dt>
        <dd>
          {input.start_date} to {input.objective_date}
        </dd>
      </div>
      <div>
        <dt>Contribution</dt>
        <dd>
          {moneyFormatter.format(input.per_cadence_contribution)} every {input.cadence} month{input.cadence > 1 ? "s" : ""}
        </dd>
      </div>
      <div>
        <dt>CVaR alpha</dt>
        <dd>{input.cvar_alpha}</dd>
      </div>
      <div>
        <dt>Holdings</dt>
        <dd>{mapToText(input.initial_holdings) || "None"}</dd>
      </div>
      <div>
        <dt>Minimum weights</dt>
        <dd>{mapToText(input.minimum_weights) || "None"}</dd>
      </div>
      <div>
        <dt>Maximum weights</dt>
        <dd>{mapToText(input.maximum_weights) || "None"}</dd>
      </div>
      <div>
        <dt>Minimum effective assets</dt>
        <dd>{input.min_effective_assets ?? "Auto"}</dd>
      </div>
    </dl>
  );
}

function Field({ label, helper, children }) {
  return (
    <label className="field">
      <span>
        {label}
        {helper && (
          <span className="help" title={helper}>
            <CircleHelp size={14} />
          </span>
        )}
      </span>
      {children}
    </label>
  );
}

function Stat({ label, value }) {
  return (
    <div>
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function setFormField(setForm, field, value) {
  setForm((current) => ({ ...current, [field]: value }));
}

function setPortfolioRow(setForm, id, field, value) {
  setForm((current) => ({
    ...current,
    portfolioRows: current.portfolioRows.map((row) => (row.id === id ? { ...row, [field]: value } : row)),
  }));
}

function addPortfolioRow(setForm) {
  setForm((current) => ({
    ...current,
    portfolioRows: [
      ...current.portfolioRows,
      { id: `asset-${Date.now()}`, ticker: "", holding: "", minWeight: "", maxWeight: "" },
    ],
  }));
}

function removePortfolioRow(setForm, id) {
  setForm((current) => ({
    ...current,
    portfolioRows: current.portfolioRows.length > 1 ? current.portfolioRows.filter((row) => row.id !== id) : current.portfolioRows,
  }));
}

function defaultsToForm(defaults) {
  return {
    ...defaults,
    investment_date: defaults.investment_date ?? "",
    cvar_limit_ratio: defaults.cvar_limit_ratio ?? "",
    portfolioRows: portfolioRowsFromInput(defaults),
  };
}

function portfolioRowsFromInput(input) {
  const tickers = input.tickers?.length ? input.tickers : [""];
  return tickers.map((ticker, index) => ({
    id: `${ticker || "asset"}-${index}`,
    ticker,
    holding: input.initial_holdings?.[ticker] ?? "",
    minWeight: input.minimum_weights?.[ticker] ?? "",
    maxWeight: input.maximum_weights?.[ticker] ?? "",
  }));
}

function formToPayload(form) {
  const portfolio = portfolioRowsToPayload(form.portfolioRows);
  const payload = {
    tickers: portfolio.tickers,
    market_factor: form.market_factor.trim().toUpperCase(),
    investment_date_rule: form.investment_date_rule,
    investment_date:
      form.investment_date_rule === "date" ? requiredNumber(form.investment_date, "Investment day") : null,
    date_mapping_policy: form.date_mapping_policy,
    cvar_alpha: requiredNumber(form.cvar_alpha, "CVaR alpha"),
    cvar_limit_ratio: optionalNumber(form.cvar_limit_ratio),
    start_date: form.start_date,
    objective_date: form.objective_date,
    initial_holdings: portfolio.initial_holdings,
    cadence: Number(form.cadence),
    per_cadence_contribution: requiredNumber(form.per_cadence_contribution, "Contribution"),
    minimum_weights: portfolio.minimum_weights,
    maximum_weights: portfolio.maximum_weights,
    min_effective_assets: optionalNumber(form.min_effective_assets),
    entropy_tau: requiredNumber(form.entropy_tau, "Entropy tau"),
    cvar_gamma: requiredNumber(form.cvar_gamma, "Loss aversion"),
    random_seed: Number(form.random_seed || 42),
    solver: form.solver,
  };
  if (!payload.market_factor) throw new Error("Market factor is required.");
  return payload;
}

function portfolioRowsToPayload(rows) {
  const tickers = [];
  const seen = new Set();
  const initial_holdings = {};
  const minimum_weights = {};
  const maximum_weights = {};
  for (const row of rows) {
    const ticker = row.ticker.trim().toUpperCase();
    if (!ticker) continue;
    if (seen.has(ticker)) throw new Error(`Duplicate ticker: ${ticker}`);
    seen.add(ticker);
    tickers.push(ticker);
    assignOptionalNumber(initial_holdings, ticker, row.holding, `initial holding for ${ticker}`);
    assignOptionalNumber(minimum_weights, ticker, row.minWeight, `minimum weight for ${ticker}`);
    assignOptionalNumber(maximum_weights, ticker, row.maxWeight, `maximum weight for ${ticker}`);
  }
  if (!tickers.length) throw new Error("At least one portfolio ticker is required.");
  return {
    tickers,
    initial_holdings: objectOrNull(initial_holdings),
    minimum_weights: objectOrNull(minimum_weights),
    maximum_weights: objectOrNull(maximum_weights),
  };
}

function assignOptionalNumber(target, key, value, label) {
  if (value === null || value === undefined || value === "") return;
  const parsed = Number(value);
  if (!Number.isFinite(parsed) || parsed < 0) throw new Error(`${label} must be a non-negative number.`);
  target[key] = parsed;
}

function objectOrNull(value) {
  return Object.keys(value).length ? value : null;
}

function mapToText(value) {
  if (!value) return "";
  return Object.entries(value)
    .map(([key, amount]) => `${key}: ${amount}`)
    .join("\n");
}

function requiredNumber(value, label) {
  const parsed = Number(value);
  if (!Number.isFinite(parsed)) throw new Error(`${label} must be a number.`);
  return parsed;
}

function optionalNumber(value) {
  if (value === null || value === undefined || value === "") return null;
  const parsed = Number(value);
  if (!Number.isFinite(parsed)) throw new Error("Optional numeric field is invalid.");
  return parsed;
}

function estimateHorizon(startValue, endValue) {
  const start = new Date(startValue);
  const end = new Date(endValue);
  if (Number.isNaN(start.getTime()) || Number.isNaN(end.getTime()) || end <= start) return Number.NaN;
  let months = (end.getUTCFullYear() - start.getUTCFullYear()) * 12 + (end.getUTCMonth() - start.getUTCMonth());
  const shifted = new Date(Date.UTC(start.getUTCFullYear(), start.getUTCMonth() + months, start.getUTCDate()));
  if (shifted > end) months -= 1;
  return months;
}

function todayIso() {
  return new Date().toISOString().slice(0, 10);
}

function addYearsIso(dateValue, years) {
  const date = new Date(dateValue);
  date.setUTCFullYear(date.getUTCFullYear() + years);
  return date.toISOString().slice(0, 10);
}

function formatPct(value) {
  return `${(value * 100).toFixed(2)}%`;
}

function diversificationSummary(value) {
  const parsed = Number(value);
  if (!Number.isFinite(parsed) || parsed <= 0) return "Auto HHI";
  return `${Math.trunc(parsed)}+ assets`;
}

function allocationBarWidth(weight) {
  const percentage = Number(weight) * 100;
  if (!Number.isFinite(percentage) || percentage <= 0) return "0%";
  return `${Math.min(100, Math.max(1, percentage))}%`;
}

function validationMessage(body) {
  if (Array.isArray(body?.detail)) {
    return body.detail.map(formatValidationItem).join(" ");
  }
  return body?.detail || "The request could not be submitted.";
}

function formatValidationItem(item) {
  const field = item.loc?.slice(-1)[0] ?? "input";
  const message = String(item.msg || "Invalid value.").replace(/^Value error,\s*/i, "");
  return field === "body" ? message : `${field}: ${message}`;
}

export default App;
