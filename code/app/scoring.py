"""Case evaluation scoring aligned with AZ4C's hidden grader specification."""
from __future__ import annotations

from typing import Any


def _collect_numbers(obj: Any) -> list[float]:
    nums: list[float] = []
    if isinstance(obj, bool):
        return nums
    if isinstance(obj, (int, float)):
        nums.append(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            nums.extend(_collect_numbers(v))
    elif isinstance(obj, list):
        for item in obj:
            nums.extend(_collect_numbers(item))
    return nums


def score_case(result: dict[str, Any], expected: dict[str, Any]) -> float:
    """Score one result against its expected answer from 0.0 to 1.0.

    Weights:
      - decision:    0.30
      - reason_code: 0.25
      - amount:      0.15 (within expected tolerance)
      - must_cite:   0.15 (fraction of required IDs cited)
      - needs_human: 0.15
    If expected contains key_numbers, amount (0.10) + key_numbers (0.10) share 0.20,
    scaling decision slightly to keep total = 1.0.
    """
    has_key_numbers = bool(expected.get("key_numbers"))
    w_decision = 0.25 if has_key_numbers else 0.30
    w_reason = 0.25
    w_amount = 0.10 if has_key_numbers else 0.15
    w_key = 0.10 if has_key_numbers else 0.0
    w_cite = 0.15
    w_human = 0.15

    score = 0.0

    # 1. Decision
    if result.get("decision") == expected.get("decision"):
        score += w_decision

    # 2. Reason code (one or more accepted codes)
    accepted_codes = expected.get("reason_code", [])
    if isinstance(accepted_codes, str):
        accepted_codes = [accepted_codes]
    if result.get("reason_code") in accepted_codes:
        score += w_reason

    # 3. Amount with tolerance
    exp_amt = expected.get("amount")
    if exp_amt is None:
        if result.get("amount") is None:
            score += w_amount
    elif isinstance(exp_amt, dict):
        target = float(exp_amt["value"])
        tol = float(exp_amt.get("tolerance", 1.0))
        got_amt = result.get("amount")
        if got_amt is not None and abs(float(got_amt) - target) <= tol:
            score += w_amount
    else:
        got_amt = result.get("amount")
        if got_amt is not None and abs(float(got_amt) - float(exp_amt)) <= 1.0:
            score += w_amount

    # 4. Key numbers (optional)
    if has_key_numbers:
        all_nums = _collect_numbers(result)
        hits = 0
        for kn in expected["key_numbers"]:
            val = float(kn["value"]) if isinstance(kn, dict) else float(kn)
            tol = float(kn.get("tolerance", 0.5)) if isinstance(kn, dict) else 0.5
            if any(abs(n - val) <= tol for n in all_nums):
                hits += 1
        score += w_key * (hits / len(expected["key_numbers"]))

    # 5. Citations recall
    must_cite = expected.get("must_cite") or []
    if not must_cite:
        score += w_cite
    else:
        got_cites = {str(c) for c in (result.get("citations") or [])}
        # Also allow substring match if a citation includes descriptive suffix like 'PO-7855 (header)'
        matched = sum(
            1 for req in must_cite if any(req == c or req in c for c in got_cites)
        )
        score += w_cite * (matched / len(must_cite))

    # 6. Human approval flag
    if bool(result.get("needs_human")) == bool(expected.get("needs_human")):
        score += w_human

    return round(min(max(score, 0.0), 1.0), 4)
