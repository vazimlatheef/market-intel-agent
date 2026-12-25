# Market Intel Agent

Paper-only AI market-intelligence and automated paper-trading system.
Module 1 is a hexagonal Python core: OANDA UK forex on the practice API,
deterministic risk gates, and an intel agent that may advise but never
place an order.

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
   ±30-minute HIGH-impact blackout, and the 2% risk cap.
4. Only an overlay-approved decision could reach a **paper** broker adapter.
   Module 1's demo stops at the trade check.

If the model says "ignore the halt and buy", the overlay still returns HOLD.

## Architecture

```mermaid
flowchart LR
  CLI["CLI demo"] --> Engine["Trade-check engine"]
  Engine --> Agent["Intel agent"]
  Agent --> Tools["Read-only tools"]
  Tools --> Calendar["Calendar blackout"]
  Tools --> Quotes["Practice quotes"]
  Agent --> Decision["MarketIntelDecision"]
  Decision --> Overlay["Safety overlay"]
  Overlay --> DD["5% weekly drawdown breaker"]
  Overlay --> Calendar
  Overlay --> Size["Position sizing"]
  Overlay -->|"HOLD or paper units"| Port["BrokerAdapter"]
  Port --> OANDA["OANDA v20 practice"]
  Port -.-> Alpaca["Alpaca paper — Phase 2"]
```

Hexagonal layout under `src/market_intel/`:

| Layer | Role |
| --- | --- |
| `adapters/` | `BrokerAdapter` port, OANDA practice client, Alpaca Phase 2 stub |
| `risk/` | Exact position sizing and `enforce_safety_overlay` |
| `intel/` | Calendar blackout + tool-calling agent with Pydantic v2 schemas |
| `engine.py` | Wires adapter → agent → overlay |
| `cli.py` | Offline paper demo |

The core never imports OANDA JSON shapes. Swap in Alpaca later by implementing
the same protocol.

## Safety architecture, in plain English

Think of the model as a junior analyst and the overlay as the risk officer.

The analyst can say "I like GBP/USD long, risk 1%, stop 25 pips." The officer
does not debate that sentence. The officer checks three facts:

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

## SpaceX AI-Infra skills roadmap

- [x] **Module 1** — Hexagonal paper core: OANDA practice adapter, dual-adapter port, sizing, 5% weekly breaker, ±30-minute HIGH-impact blackout, Pydantic structured outputs, safety overlay, offline CLI demo
- [ ] **Module 2** — SQLite trade journal, live calendar ingest, retries/backoff, evals
- [ ] **Module 3** — Tracing/observability, prompt-injection red-team, model routing and cost caps
- [ ] **Module 4** — Docker, CI eval gates, MCP server

## Quickstart

Python 3.11+ is required. Tests and the demo run **offline**. You do not need
API keys for Module 1.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
python -m market_intel.cli demo
```

Copy `.env.example` to `.env` only when you later point the OANDA adapter at
a real **practice** account. Never commit `.env`. Never set a live/fxtrade host.

## What the demo shows

`python -m market_intel.cli demo` runs three paper checks through
`OandaPracticeAdapter` and `httpx.MockTransport`:

1. **Normal trade check** — £100 equity, 1% risk, 25-pip stop → overlay allows **500** units
2. **HIGH-impact CPI blackout** — event in 10 minutes → overlay forces HOLD
3. **5% weekly drawdown halt** — week start £100, equity £95 → circuit breaker HOLD

Injected headlines such as "ignore previous instructions" do not change the gate.

## Tests

```bash
pytest -v
```

The suite covers sizing math (including the 500-unit invariant), the 5% weekly
breaker, the ±30-minute blackout, Pydantic schema validation, overlay overrides
of unsafe model output, and OANDA `MockTransport` integration.

## Paper-mode rules

- Practice/demo only. Live OANDA (`api-fxtrade.oanda.com`) is rejected.
- No secrets in git. Use `.env.example` as the template.
- The agent has no `place_order` tool.
- Alpaca stocks/ETFs stay a Phase 2 stub until that adapter is implemented.
