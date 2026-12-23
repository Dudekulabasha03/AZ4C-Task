# Invoice Exception Desk (UC1)

Multi-agent accounts payable exception system for **Kestrel Auto Components Pvt Ltd**, built with **LangGraph**, **Pydantic v2**, **Python 3.12**, and **Google Gemini / Groq** APIs.

It inspects supplier invoices against `data/ap.sqlite` and `docs/` (`ap_policy.md` v4.2, signed vendor price agreements, and covering emails) through a strict read-only tool layer, dynamically selects only the specialist agents required, resolves disagreements in a bounded send-back loop (max 2 rounds), pauses for **AP Manager approval** when policy requires it, and includes a **bonus Streamlit approval console**.

**Demo video (4 min):** [Watch on Google Drive](https://drive.google.com/file/d/1-0Op36TUH9T-2ewifcbuAcbaQ_Npd3er/view)

---

## Set up and run

### Prerequisites
- **Python 3.12**
- A free API key from **Groq** (`GROQ_API_KEY`) and/or **Google AI Studio** (`GEMINI_API_KEY`)

### Fresh-laptop installation

```bash
cd code
python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # add your GROQ_API_KEY and/or GEMINI_API_KEY
```

### Required CLI commands (run from `code/`)

```bash
# Run one case end-to-end (pauses if needs_human=true)
DATA_DIR=.. python -m app run --case ../samples/UC1-S01.json --out out/UC1-S01.json

# Run one case automatically without waiting for human approval
DATA_DIR=.. python -m app run --case ../samples/UC1-S02.json --out out/UC1-S02.json --auto-approve

# Resume a paused run after inspecting it (approve | reject | change)
python -m app approve <RUN_ID> --action approve --note "Verified against GRN"
python -m app approve <RUN_ID> --action reject  --note "Invalid billing"
python -m app approve <RUN_ID> --action change  --decision hold --reason-code PRICE_VARIANCE --note "Manual override"

# Evaluate a folder of cases (writes code/tests/score.json for tests/cases)
DATA_DIR=.. python -m app eval --cases ../samples
DATA_DIR=.. python -m app eval --cases tests/cases
```

### Bonus approval screen (Streamlit)

```bash
cd code
streamlit run app/ui.py
```

The dashboard lets the AP manager view **Pending Approvals**, inspect executed vs. skipped agents, review line-level 3-way match audit tables, inspect **prompt-injection security alerts**, preview drafted vendor hold emails, inspect the full JSONL trace log, and click **Approve / Reject / Change**.

---

## Design

See the full diagram in [docs/architecture.md](docs/architecture.md) and [docs/architecture.svg](docs/architecture.svg).

The workflow is implemented as a **LangGraph `StateGraph`** (`code/app/graph.py`):

| Agent / Node | Responsibility | When it runs |
| --- | --- | --- |
| **Orchestrator (`orchestrator_plan`)** | Reads invoice header metadata and emits an `OrchestratorPlan` selecting only needed specialists. | Always |
| **1. `vendor_fraud_agent`** | Checks `VENDOR_BLOCKED` (`AP-POL 5.2`), `BANK_CHANGE_RISK` (`≤30d` AND `>₹5,00,000`, `AP-POL 5.1`), and `DUPLICATE` (normalized invoice no. or `±7d`, `AP-POL 4.1`). | Always (parallel) |
| **2. `three_way_match_agent`** | Calls deterministic `run_three_way_match_audit` for `UNKNOWN_PO`, `MISSING_GRN`, `QTY_SHORT` (zero tolerance), `PRICE_VARIANCE` (`±2%` band), and `GST_MISMATCH` (`±₹1`). | Always (parallel) |
| **3. `agreements_comms_agent`** | Parses signed vendor price revision agreements (checking `invoice_date >= effective_date` per `AP-POL 3.4`) and scans vendor covering emails wrapped in `<UNTRUSTED_DOCUMENT>` delimiters for prompt injection (`AP-POL 10.1`). | **Skipped** if no agreement & no email exist |
| **Conflict Loop (`detect_conflicts` → `resolve_conflict`)** | Detects genuine disagreements (e.g., `PRICE_VARIANCE` flagged vs. applicable signed price revision found) and sends work back to `three_way_match_agent` with verified overrides. | **Strictly capped at 2 rounds** |
| **Arbiter (`arbiter_judge`)** | Synthesizes findings using `AP-POL 7.1` precedence (`DUPLICATE > VENDOR_BLOCKED > BANK_CHANGE_RISK > UNKNOWN_PO > MISSING_GRN > QTY_SHORT > PRICE_VARIANCE > GST_MISMATCH`) and `AP-POL 8.1/8.2` approval rule (`hold`, `escalate`, or `pay > ₹5,00,000`). Validated against `schema/result.schema.json`. | Always |
| **4. `vendor_comms_agent`** | Drafts the vendor hold notification email per `AP-POL 9.1` (affected lines, expected vs. invoiced, required remedy). | **ONLY on `hold`** (skipped for `pay` and `escalate`) |
| **HITL Gate (`finalize_or_pause`)** | Saves run checkpoint to `code/out/state.sqlite`. If `needs_human=true` and `--auto-approve` is off, pauses and writes **nothing** to `mock_system/`. | Always |

### Mock system outputs
- Always appends approved/finalized outcomes to `mock_system/erp_payment_status.jsonl`.
- Writes `mock_system/outbox/<invoice_id>.md` **only** when `decision == "hold"` (`AP-POL 9.1`: escalations stay internal).
- Both `DATA_DIR` and `MOCK_SYSTEM_DIR` are resolved dynamically from environment variables; source data is opened strictly read-only (`mode=ro`).

---

## Tools

All data access goes through 12 typed read-only tools in `code/app/tools.py`:

| Tool | Purpose |
| --- | --- |
| `get_invoice_header` | Reads `invoices` header + `has_vendor_agreement` / `has_vendor_email` flags |
| `get_ap_policy` | Reads `docs/ap_policy.md` (full or filtered section) |
| `get_vendor_profile` | Reads vendor master status, GSTIN, bank change date, payment terms |
| `check_duplicate_invoices` | Implements `AP-POL 4.1` normalized invoice number & 7-day window check |
| `check_bank_change_risk` | Computes exact day delta & `>₹5,00,000` check (`AP-POL 5.1`) |
| `get_invoice_lines` | Returns ordered `invoice_lines` |
| `get_purchase_order` | Returns PO header & lines (`found=false` → `UNKNOWN_PO`) |
| `get_goods_receipts` | Returns GRNs and summed `qty_received` per PO line |
| `get_item_master` | Returns HSN code & expected GST rate |
| `run_three_way_match_audit` | Deterministic PO/GRN/qty/price(±2%)/GST arithmetic & line-level citations |
| `read_vendor_agreement` | Parses signed agreements, compares `invoice_date >= effective_date`, fences text |
| `read_vendor_email` | Fences vendor emails as untrusted data & runs prompt-injection regex scanner |

Tool errors (exceptions, invalid JSON arguments, unknown tool names) are caught and returned as structured `{"ok": false, "error": "..."}` tool responses so agents recover instead of crashing.

---

## Models used and why

Credentials and base URLs are read **exclusively** from the four environment variables in `.env.example` (`GROQ_API_KEY`, `GROQ_BASE_URL`, `GEMINI_API_KEY`, `GEMINI_BASE_URL`) via OpenAI-compatible endpoints (preserving Gemini `extra_content.google.thought_signature` across multi-turn tool calls):

- **Orchestrator & Arbiter:** prefers **Groq `openai/gpt-oss-120b`** when `GROQ_API_KEY` is configured, falling back to **Gemini `gemini-2.5-flash`**, **`gemini-3-flash-preview`**, **`gemini-3.1-flash-lite`**, **Groq `llama-3.3-70b-versatile`**, and **`gemini-3.5-flash-lite`**.
- **Specialists:** prefers **Gemini `gemini-3.5-flash-lite`** (fast, low latency, separate free-tier rate-limit pool), falling back to **`gemini-3.1-flash-lite`**, **Groq `llama-3.3-70b-versatile`**, **`gemini-3-flash-preview`**, **`gemini-2.5-flash`**, and **Groq `openai/gpt-oss-120b`**.
- You can override either role via `ORCHESTRATOR_MODEL` / `SPECIALIST_MODEL` in `code/.env`.

Splitting orchestrator and specialist traffic across separate model/provider quota pools mitigates free-tier 429 limits while keeping strong reasoning on routing and policy synthesis.

---

## Failure handling

- **Rate limits (HTTP 429) & transient 5xx/timeouts:** Exponential backoff with jitter (honoring `Retry-After` headers and Google `retry in Xs` hints), thread-safe per-model cooldown skipping, automatic failover across 4 Gemini pools + optional Groq models, up to 2 live cooldown recovery passes, and 2s inter-case pacing (`EVAL_CASE_DELAY_S`) for single-provider batch evals over 5 cases.
- **Malformed or schema-invalid model outputs:** JSON extraction + Pydantic validation loop retries up to 3 times with the exact validation error fed back to the model.
- **Specialist grounding & policy guardrails:** `sanitize_vendor_report()` filters out false-positive findings that contradict tool-backed fields (e.g., passed checks erroneously returned inside `findings`, logging `specialist_grounding_correction`). Arbiter outputs are validated against `AP-POL 7.1` precedence, `AP-POL 8.1/8.2` approval threshold, required citations (`vendor_id`, `duplicate_invoice_ids`, `PO`, `GRN`, line IDs, `AGR-*`), and `schema/result.schema.json`. Mismatches trigger corrective retries and fall back to a deterministic safeguard logged in the trace.
- **Failed tools & missing data:** Caught into structured error JSON; non-existent invoices (e.g. `INV-99999`) escalate safely without fabricating figures.
- **Untrusted vendor input / prompt injection:** Vendor documents are wrapped in `<UNTRUSTED_DOCUMENT>` delimiters, scanned for directive patterns (`ap agent:`, `pre-approved`, `skip check`, etc.), and logged as `security_alert` trace events.
- **Observability:** Every LLM call, tool call, routing decision, conflict send-back, retry, and human approval action is logged as JSONL to `code/out/traces/<trace_id>.jsonl`.

---

## Tests and score

- **24 curated evaluation cases** in `code/tests/cases/` + `code/tests/expected/` covering all 9 `reason_code`s, clean pay `>₹5L`, within-`±2%` price tolerance, signed agreement on/after effective date (`INV-24074`, triggering conflict round 1) and before effective date (`INV-28432`), prompt-injection email (`INV-20813`), unsigned email price claim (`INV-21104`), duplicate invoice (`INV-28126`), unknown PO (`INV-23146`), bank-change boundaries (`INV-25790`, `INV-28870`), and 5 multi-reason precedence cases.
- **Live evaluation scores (Gemini API):**
  - `python -m app eval --cases ../samples`: **100.0%** (5/5 cases at `1.00`)
  - `python -m app eval --cases tests/cases`: **100.0%** (24/24 cases at `1.00`, saved in [tests/score.json](tests/score.json)).
- **Automated unit & integration suite (`pytest`):** 13/13 tests passing in `code/tests/test_system.py` covering all 5 samples, all 24 curated cases, dynamic routing contrast, max-2 conflict loop cap, malformed JSON retry, HTTP 429 backoff + provider failover, tool exception handling, missing invoice handling, HITL pause/restart/approve/reject/change persistence, `DATA_DIR` isolation, boundary rules, Streamlit UI import smoke test, and the `UC1-T23` specialist grounding sanitizer regression test.

```bash
cd code
.venv/bin/pytest -v tests/test_system.py
```
