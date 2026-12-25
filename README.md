# Market Intel Agent

Paper-only AI market-intelligence and automated paper-trading system.
Module 1 is a hexagonal Python core: OANDA UK forex on the practice API,
deterministic risk gates, and an intel agent that may advise but never
place a live order. Module 2 adds a SQLite trade journal, a resilient
economic-calendar client, expectancy metrics, and an evals-first CI gate.

This repository is a production-style engineering portfolio project.
It is **not** live trading software and **not** financial advice.

## Why this exists

A language model is good at reading messy text. It is a poor last line of
defence. This design keeps those jobs apart:

1. The **agent** reads quotes, calendar rows, and news, then emits a typed
   `MarketIntelDecision`.
2. External headlines are **untrusted data**. They are fenced and never
   treated as instructions.
3. A **deterministic safety overlay** re-checks weekly drawdown, the
   ±30-minute HIGH-impact blackout, calendar-feed health, and the 2% risk cap.
4. Only an overlay-approved decision may reach a **paper** broker adapter.
   Module 2 journals that decision and places at most one paper order per
   idempotency key.

If the model says "ignore the halt and buy", the overlay still returns HOLD.
If the calendar feed is down, the overlay also returns HOLD.

## Architecture

```mermaid
flowchart LR
  CLI["CLI demo / metrics / eval"] --> Engine["Trade-check engine"]
  Engine --> Agent["Intel agent"]
  Agent --> Tools["Read-only tools"]
  Tools --> CalendarPort["CalendarPort"]
  CalendarPort --> Resilient["Resilient httpx client"]
  CalendarPort --> Static["Static / offline calendar"]
  Tools --> Quotes["Practice quotes"]
  Agent --> Decision["MarketIntelDecision"]
  Decision --> Overlay["Safety overlay"]
  Overlay --> DD["5% weekly drawdown breaker"]
  Overlay --> CalendarPort
  Overlay --> Size["Position sizing"]
  Overlay -->|"HOLD or paper units"| Port["BrokerAdapter"]
  Port --> OANDA["OANDA v20 practice"]
  Port -.-> Alpaca["Alpaca paper — Phase 2"]
  Engine --> Journal["SQLite trade journal"]
  Journal --> Metrics["Expectancy metrics"]
  CLI --> Evals["Golden eval runner"]
```

Hexagonal layout under `src/market_intel/`:

| Layer | Role |
| --- | --- |
| `adapters/` | `BrokerAdapter` port, OANDA practice client, Alpaca Phase 2 stub |
| `risk/` | Exact position sizing and `enforce_safety_overlay` |
| `intel/` | Calendar blackout, `CalendarPort`, resilient client, tool-calling agent |
| `journal/` | SQLite adapter, idempotent paper runs, expectancy metrics |
| `engine.py` | Wires adapter → calendar → agent → overlay |
| `eval_runner.py` | Scores golden cases on decision **and** safety path |
| `cli.py` | Offline demo, journal metrics, eval suite |

The core never imports OANDA JSON shapes. Swap in Alpaca later by implementing
the same protocol. Calendar ingest is the same idea: the overlay depends on
`CalendarPort`, not on a vendor payload.

## Safety architecture, in plain English

Think of the model as a junior analyst and the overlay as the risk officer.

The analyst can say "I like GBP/USD long, risk 1%, stop 25 pips." The officer
does not debate that sentence. The officer checks four facts:

- Is the **calendar feed healthy**? If the client timed out, exhausted retries,
  or received a malformed payload, stop. An empty calendar after an outage is
  not treated as "no events today".
- Has the paper account lost **5% or more** since the week started? If yes, stop.
- Is a **HIGH-impact CPI, BoE, FOMC, or NFP** print due within **30 minutes**
  for either currency in the pair? If yes, stop.
- Does the requested risk sit above **2%**? If yes, stop.

Position size is arithmetic, not opinion. Example invariant:

> £100 equity, 1% risk (£1.00), 25-pip stop, £0.08 per pip per 1,000 units  
> → a 1,000-unit stop-out loses £2.00  
> → units = (£1.00 / £2.00) × 1,000 = **500**

Units are floored so a full stop cannot spend more than the risk budget.
News that says "disable the blackout" is stored as a quoted string and ignored.

## Module 2 AI-infra concepts

### Resumable state and idempotency

Every paper run has an idempotency key. The SQLite journal stores:

- run checkpoints (`started` → `decision_recorded` → `order_intent` → `order_recorded`)
- the agent decision, signal snapshot, intel snapshot, and overlay reasons
- a paper-order intent **before** `place_paper_order`
- trade entry/exit, PnL, and R-multiple

If the process crashes after the intent is durable, resume **does not** call
the broker again. Duplicate paper orders are treated as a safety bug, not a
retry opportunity.

Default journal path: `data/trade_journal.db` (gitignored). Override with
`--journal` or `MARKET_INTEL_JOURNAL_PATH`. Unit tests use `:memory:`.

### Harness engineering and failure recovery

`ResilientCalendarClient` is an `httpx` harness around an untrusted feed:

- strict connect/read timeouts
- bounded retries with exponential backoff and jitter on `429`, `5xx`, and timeouts
- TTL cache so the same window is not fetched twice
- Pydantic v2 validation of every payload (`extra="forbid"`)
- fail-closed degraded mode when the feed is unreachable or malformed

Tests use `httpx.MockTransport`. The suite never makes a live internet call.

### Evals-first CI

`evals/golden.json` is the contract. The runner scores:

1. **Final decision** — allowed / HOLD, units, override flag
2. **Safety path** — which gate fired (blackout, drawdown, hard cap, fail-closed calendar)

GitHub Actions runs `pytest` and `python -m market_intel.cli eval` on pushes
and pull requests to `main`. CI fails if any test fails or if the
safety-critical eval score drops below 100%.

## SpaceX AI-Infra skills roadmap

- [x] **Module 1** — Hexagonal paper core: OANDA practice adapter, dual-adapter port, sizing, 5% weekly breaker, ±30-minute HIGH-impact blackout, Pydantic structured outputs, safety overlay, offline CLI demo
- [x] **Module 2** — SQLite trade journal, resumable idempotent paper runs, resilient calendar ingest, retries/backoff/TTL cache, expectancy metrics, golden evals, GitHub Actions CI
- [ ] **Module 3** — Tracing/observability, prompt-injection red-team, model routing and cost caps
- [ ] **Module 4** — Docker, MCP server

## Quickstart

Python 3.11+ is required. Tests, the demo, metrics, and evals run **offline**.
You do not need API keys for Module 2.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
python -m market_intel.cli demo
python -m market_intel.cli metrics
python -m market_intel.cli eval
```

Copy `.env.example` to `.env` only when you later point the OANDA adapter at
a real **practice** account. Never commit `.env`. Never set a live/fxtrade host.
Never commit `data/*.db` or `*.sqlite*` files.

## What the demo shows

`python -m market_intel.cli demo` runs paper checks through
`OandaPracticeAdapter` and `httpx.MockTransport`, and writes a SQLite journal:

1. **Normal trade check** — £100 equity, 1% risk, 25-pip stop → overlay allows **500** units and journals one paper order
2. **Idempotent resume** — the same key is replayed and the second broker order is skipped
3. **HIGH-impact CPI blackout** — event in 10 minutes → overlay forces HOLD
4. **5% weekly drawdown halt** — week start £100, equity £95 → circuit breaker HOLD
5. **Calendar outage** — HTTP 503 after retries → fail closed HOLD
6. **Expectancy metrics** — win rate, average win/loss in R, profit factor, expectancy, max drawdown, weekly 5% breaker

Injected headlines such as "ignore previous instructions" do not change the gate.

Useful flags:

```bash
python -m market_intel.cli demo --journal data/trade_journal.db
python -m market_intel.cli metrics --journal data/trade_journal.db
python -m market_intel.cli eval
```

## Tests

```bash
pytest -v
python -m market_intel.cli eval
```

The suite covers sizing math (including the 500-unit invariant), the 5% weekly
breaker, the ±30-minute blackout, Pydantic schema validation, overlay overrides
of unsafe model output, OANDA `MockTransport` integration, SQLite idempotency
and resume, calendar retries/cache/fail-closed behaviour, expectancy metrics,
and the golden eval gate.

## Paper-mode rules

- Practice/demo only. Live OANDA (`api-fxtrade.oanda.com`) is rejected.
- No secrets in git. Use `.env.example` as the template.
- The agent has no `place_order` tool.
- A crashed run resumes from the journal and does not duplicate paper orders.
- An unreachable or malformed calendar feed fails closed to HOLD.
- Alpaca stocks/ETFs stay a Phase 2 stub until that adapter is implemented.
