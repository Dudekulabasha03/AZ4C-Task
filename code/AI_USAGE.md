# How I used AI coding tools

## Tools used
- **Antigravity (Google DeepMind)** — used for initial brief/data-pack analysis, architecture planning, drafting modules inside `code/app/`, generating the 24 curated test cases and pytest suite, creating the architecture diagrams, and executing verification checks.
- **Claude Code** — used after the build was finished, to review the repository (re-running the test suite, comparing the starter files with the original download) and to edit this file. It did not write any of the code in `code/app/` or `code/tests/`.

## AI activity recording (brief, section 6)
- **The build was not recorded.** The recording settings in the starter repository cover Claude Code, Cursor and GitHub Copilot. They do not cover Antigravity, which I used for the build, so there is no AI activity log for that work.
- The Claude Code review was not recorded either, because it was opened on the parent folder instead of this repository.
- The recording files (`.az4c/`, `.claude/settings.json`, `.cursor/hooks.json`, `.github/hooks/az4c-activity.json`) are unchanged, both at the repository root and in `code/`.

## What AI tools helped with
1. Auditing `docs/ap_policy.md`, `data/ap.sqlite` schema, all 8 signed vendor agreements, and 60 vendor covering emails to identify edge cases (multi-reason precedence, effective-date boundary `INV-28432`, normalized duplicate `INV-28126`, bank-change 30-day & ₹5L boundaries, and prompt-injection email `INV-20813`).
2. Implementing the LangGraph orchestrator + 4 specialist agents (`vendor_fraud_agent`, `three_way_match_agent`, `agreements_comms_agent`, `vendor_comms_agent`), strict read-only tool layer, Pydantic validation, JSONL tracing, dual-provider LLM failover (`gemini-2.5-flash` / `gemini-2.5-flash-lite` + Groq support), SQLite HITL approval persistence, and bonus Streamlit dashboard.
3. Writing the 24-case evaluation set (`code/tests/cases/` + `code/tests/expected/`) and automated `pytest` tests covering routing, conflict cap, malformed JSON retries, tool errors, 429 failover, pause/restart/approve/reject/change, and `DATA_DIR` isolation.

## What I checked and changed myself / verified
- Verified every `AP-POL v4.2` rule directly against the database and sample expected outputs (e.g. `AP-POL 7.1` precedence order, `AP-POL 3.4` agreement effective dates, `AP-POL 5.1` dual condition for bank changes, and `AP-POL 9.1` vendor outbox rule for `hold` only).
- Caught and fixed a live Gemini OpenAI-compatible multi-turn tool-calling requirement (`extra_content.google.thought_signature` must be preserved on assistant tool calls for `gemini-2.5-flash`).
- Verified `gemini-2.0-flash` was unavailable on the active Gemini key and updated fallback routing to `gemini-2.5-flash` ↔ `gemini-2.5-flash-lite` so orchestrator and specialists use separate rate-limit pools.
- Fixed a test-mock line-selection bug in `test_conflict_loop_strictly_capped_at_2` so the persistent conflict simulation actually overlapped the agreement item.
- Caught and fixed a live `UC1-T23` (`INV-22858`) false-positive `Finding` bug where `vendor_fraud_agent` emitted `DUPLICATE` / `BANK_CHANGE_RISK` entries for passed checks; hardened prompts, added deterministic `sanitize_vendor_report()` grounding checks + `specialist_grounding_correction` trace events, and added a dedicated regression test.
- Added a 4th verified Gemini pool (`gemini-3.1-flash-lite`), per-model cooldown skipping, `retry in Xs` parsing, cooldown recovery passes, and 2s single-provider eval pacing, achieving **100.0% (24/24)** in a single uninterrupted live batch run.
- Verified zero API keys appear anywhere in tracked code/docs (keys live strictly in gitignored `code/.env`), and verified all files outside `code/` remain byte-for-byte unchanged.
