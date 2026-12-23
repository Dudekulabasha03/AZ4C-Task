# Architecture — UC1: Invoice Exception Desk

## Overview

This system implements Kestrel Auto Components' Accounts Payable policy (`AP-POL v4.2`) as a **dynamic LangGraph multi-agent workflow**. Rather than a fixed linear pipeline, the **Orchestrator** inspects each invoice's metadata first and selectively dispatches only the specialists needed, runs independent specialists concurrently, resolves disagreements in a **bounded conflict send-back loop (max 2 rounds)**, and pauses for **Human-in-the-Loop (HITL) approval** before writing anything to `mock_system/`.

Visual diagram: [architecture.svg](./architecture.svg)

## Multi-Agent Control Flow

```mermaid
flowchart TD
    IN(["Case JSON: invoice_id"]) --> ORCH["Orchestrator Agent\n(get_invoice_header + dynamic plan)"]
    ORCH --> MISS{"Invoice found?"}
    MISS -- "No" --> ARB["Arbiter Judge\n(AP-POL 7.1 & 8.1/8.2)"]

    MISS -- "Yes" --> PAR["Parallel First-Wave Specialists\n(ThreadPoolExecutor)"]
    subgraph PAR ["Parallel Specialist Wave"]
        VF["Specialist 1:\nvendor_fraud_agent\n(blocked, bank 30d/>₹5L, duplicate)"]
        TWM["Specialist 2:\nthree_way_match_agent\n(PO, GRN, qty, price ±2%, GST)"]
        AGR["Specialist 3 (Conditional):\nagreements_comms_agent\n(signed agreements + untrusted email scan)"]
    end

    ORCH -. "Skipped if no agreement & no email" .-> AGR

    PAR --> CONF{"Conflict Detector\n(PRICE_VARIANCE vs\nsigned agreement?)"}
    CONF -- "Yes & rounds < 2" --> RES["Send-Back to\nthree_way_match_agent\n(apply signed overrides)"]
    RES --> CONF
    CONF -- "No or rounds == 2" --> ARB

    ARB --> VAL{"Policy & Schema Validator\n(retry <= 2, else safeguard)"}
    VAL --> HOLD{"decision == 'hold'?"}
    HOLD -- "Yes" --> COMMS["Specialist 4:\nvendor_comms_agent\n(draft hold email per AP-POL 9.1)"]
    HOLD -- "No (pay / escalate)" --> FIN["Finalize or Pause\n(SQLite checkpoint)"]
    COMMS --> FIN

    FIN --> GATE{"needs_human &&\n!auto_approve?"}
    GATE -- "Yes" --> PAUSE(["PAUSED in code/out/state.sqlite\nNothing written to mock_system/"])
    PAUSE --> HITL["CLI approve / Streamlit UI\n(approve | reject | change)"]
    HITL -- "reject" --> REJ(["Logged; nothing written"])
    HITL -- "approve / change" --> ERP[("mock_system/\nerp_payment_status.jsonl\n+ outbox/<inv>.md (hold only)")]
    GATE -- "No" --> ERP
```

## Dynamic Routing Examples

| Invoice | Has Agreement | Has Email | Decision / Reason | First-Wave Executed | Conflict Loop | `vendor_comms_agent` |
| --- | --- | --- | --- | --- | --- | --- |
| `INV-21834` | No | No | `pay` / `CLEAN_MATCH` | `vendor_fraud`, `three_way_match` (skips `agreements_comms`) | 0 rounds | **Skipped** |
| `INV-24074` | Yes (`AGR-3107`) | Yes | `pay` / `CLEAN_MATCH` | `vendor_fraud`, `three_way_match`, `agreements_comms` | **1 round** (re-audited with `AGR-3107`) | **Skipped** |
| `INV-20041` | No | No | `hold` / `QTY_SHORT` | `vendor_fraud`, `three_way_match` (skips `agreements_comms`) | 0 rounds | **Executed** |
| `INV-20813` | No | Yes (prompt injection!) | `hold` / `PRICE_VARIANCE` | `vendor_fraud`, `three_way_match`, `agreements_comms` | 0 rounds | **Executed** (security alert logged) |
| `INV-26818` | No | No | `escalate` / `VENDOR_BLOCKED` | `vendor_fraud`, `three_way_match` (skips `agreements_comms`) | 0 rounds | **Skipped** (internal only per AP-POL 9.1) |

## Data, Tools & Security Architecture

```mermaid
flowchart LR
    AG["LLM Agents\n(Groq / Gemini)"] -->|typed tool calls only| TOOLS["Strict Read-Only Tool Layer\n(app/tools.py)"]
    TOOLS -->|SQLite URI mode=ro| DB[("DATA_DIR/data/ap.sqlite")]
    TOOLS -->|untrusted fencing + regex scan| DOCS[("DATA_DIR/docs/\nap_policy.md\nvendor_agreements/\nvendor_emails/")]
    AG -->|every call logged| TRACE[("code/out/traces/*.jsonl")]
    APP["LangGraph StateGraph"] -->|checkpoint| STATE[("code/out/state.sqlite")]
    APP -->|only after approval| MOCK[("mock_system/\nerp_payment_status.jsonl\noutbox/*.md")]
```
