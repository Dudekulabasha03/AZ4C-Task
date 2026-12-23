# 3–5 Minute Demo Video Script — UC1: Invoice Exception Desk

**Target length:** ~4 minutes (`0:00` – `4:15`)  
**Required elements (Brief Section 7):** One full run, the orchestrator's plan (showing real dynamic routing), and the saved decision in `mock_system/`.

---

## Pre-Recording Setup
1. Open a terminal in `AZ4C-UC1-invoice-exception-desk/code/`.
2. Activate the Python 3.12 virtualenv:
   ```bash
   source .venv/bin/activate
   ```
3. Ensure the Streamlit bonus UI is running in another tab:
   ```bash
   streamlit run app/ui.py
   ```
   Open `http://localhost:8501` in your browser.
4. Keep `code/docs/architecture.svg` open in a tab for the 30-second intro.

---

## Timeline & Exact Commands

### `0:00 – 0:40` · Problem & Architecture Overview
- Briefly explain Kestrel Auto Components' problem: ~200 supplier invoices/day, ~15% exceptions, ~25 min/invoice manually.
- Show `code/docs/architecture.svg`:
  - **Orchestrator** inspects header metadata first and chooses only the specialists required.
  - **Parallel wave**: `vendor_fraud_agent`, `three_way_match_agent`, and conditional `agreements_comms_agent`.
  - **Bounded conflict loop** (max 2 send-back rounds) resolves PO price vs. signed agreement disagreements.
  - **Arbiter Judge** enforces `AP-POL 7.1` precedence & `AP-POL 8.1/8.2` approval gates.
  - **Conditional `vendor_comms_agent`** drafts vendor emails ONLY on `hold` (`AP-POL 9.1`).
  - **Strict read-only tool layer** (`DATA_DIR/data/ap.sqlite` `mode=ro` + untrusted `<UNTRUSTED_DOCUMENT>` fencing).

### `0:40 – 1:45` · Dynamic Routing Proof (3 Contrasting Live Runs)
Run from `code/`:
```bash
# 1) Clean match, no agreement/email -> SKIPS agreements_comms & vendor_comms
DATA_DIR=.. python -m app run --case ../samples/UC1-S01.json --out out/demo_S01.json

# 2) Signed agreement AGR-3107 -> RUNS agreements_comms + triggers conflict send-back round 1, SKIPS vendor_comms
DATA_DIR=.. python -m app run --case ../samples/UC1-S04.json --out out/demo_S04.json

# 3) Prompt-injection email + price variance -> RUNS all 4 specialists, flags & ignores injection
DATA_DIR=.. python -m app run --case tests/cases/UC1-T09.json --out out/demo_T09.json --auto-approve
```
Highlight in the terminal output:
- `Executed agents` vs. `Skipped` differs for each invoice (not a fixed linear chain).
- `UC1-S04` prints `Conflict rounds: 1` (resolved `PRICE_VARIANCE` against signed `AGR-3107`).
- `UC1-T09` prints `Security alerts: ... prompt-injection pattern(s) flagged & ignored.` and still holds for `PRICE_VARIANCE`.

### `1:45 – 2:45` · HITL Pause → Restart-Safe Approval & `mock_system/` Output
```bash
# Hold invoice pauses and writes NOTHING to mock_system/
DATA_DIR=.. python -m app run --case ../samples/UC1-S02.json --out out/demo_S02.json
```
- Point out `status=pending` and the printed `RUN-...` ID (persisted in `code/out/state.sqlite`).
- Approve via **CLI** *or* switch to the **Bonus Streamlit UI** (`http://localhost:8501` → **Pending Approvals**):
  - Show executed vs. skipped specialists, line-level 3-way match audit table, drafted vendor hold email, and JSONL trace table.
  - Click **Approve & Commit** (or run `python -m app approve <RUN_ID> --action approve --note "Verified"`).
- Show the saved files in `mock_system/`:
  ```bash
  tail -n 3 ../mock_system/erp_payment_status.jsonl
  cat ../mock_system/outbox/INV-20041.md
  ```
  Mention that escalations (`VENDOR_BLOCKED`, `DUPLICATE`, `BANK_CHANGE_RISK`, `UNKNOWN_PO`) write to `erp_payment_status.jsonl` **only** — no vendor email is ever sent (`AP-POL 9.1`).

### `2:45 – 3:35` · Traceability, Guardrails & Test Scores
```bash
# Show structured JSONL trace logging every LLM call, tool call, routing choice & alert
head -n 8 out/traces/$(python -c "import json; print(json.load(open('out/demo_S04.json'))['trace_id'])").jsonl

# Show automated suite (13/13) and final 24-case live score (100.0%)
.venv/bin/pytest -v tests/test_system.py
cat tests/score.json
```

### `3:35 – 4:00` · Wrap-Up
- Briefly mention `DATA_DIR` portability (tested on a fresh Python 3.12 virtualenv against an external copy of the data pack), exact-pinned `requirements.txt`, and zero secrets in Git.
