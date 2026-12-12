"""Part E1: measure strict ticket extraction and retry trade-offs."""

import json
from pathlib import Path

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract


TICKETS_PATH = Path("data/clean/tickets.csv")
TRADEOFF_PATH = Path("outputs/extraction_tradeoff.csv")
RESULTS_PATH = Path("outputs/extraction_results.csv")
PROMPT_CLEANING_PATH = Path("outputs/prompt_cleaning.json")
QUALITY_PATH = Path("outputs/extraction_quality.json")


def extract(ticket_id, text, max_attempts):
    """Extract one ticket, retrying failures and returning its measured metadata."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")

    feedback = ""
    prompt_chars = 0
    last_failure = ""
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        prompt_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            result = parse(raw)
        except ValueError as exc:
            last_failure = "parse"
            detail = str(exc)
        else:
            problems = check(result)
            if not problems:
                return {
                    "status": "accepted",
                    "attempts": attempt,
                    "failure_reason": "",
                    "issue_type": result["issue_type"],
                    "urgency": result["urgency"],
                    "result": result,
                    "prompt_chars": prompt_chars,
                }
            last_failure = "validation"
            detail = "; ".join(problems)

        if attempt < max_attempts:
            feedback = f"Your previous response was invalid: {detail}"

    return {
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": last_failure,
        "issue_type": "",
        "urgency": "",
        "result": None,
        "prompt_chars": prompt_chars,
    }


def _sample(path=TICKETS_PATH):
    tickets = pd.read_csv(path, dtype=str, keep_default_na=False)
    tickets = tickets.sort_values("ticket_id", kind="stable").head(300).copy()
    tickets["clean_text"] = tickets["text"].map(clean_for_prompt)
    return tickets


def run_e1(path=TICKETS_PATH):
    tickets = _sample(path)
    if len(tickets) != 300:
        raise ValueError(f"E1 requires 300 ticket rows; found {len(tickets)}")

    tradeoff_rows = []
    results_by_attempts = {}
    for max_attempts in (1, 2, 3):
        outcomes = [
            extract(row.ticket_id, row.clean_text, max_attempts)
            for row in tickets.itertuples(index=False)
        ]
        accepted = sum(outcome["status"] == "accepted" for outcome in outcomes)
        tradeoff_rows.append({
            "max_attempts": max_attempts,
            "accepted": accepted,
            "rejected": len(outcomes) - accepted,
            "mean_attempts": sum(o["attempts"] for o in outcomes) / len(outcomes),
            "prompt_chars": sum(o["prompt_chars"] for o in outcomes),
        })
        results_by_attempts[max_attempts] = outcomes

    TRADEOFF_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        tradeoff_rows,
        columns=["max_attempts", "accepted", "rejected", "mean_attempts", "prompt_chars"],
    ).to_csv(TRADEOFF_PATH, index=False)

    outcomes = results_by_attempts[2]
    result_rows = []
    agreement = []
    category_map = {
        "billing": "billing",
        "router": "technical",
        "roaming": "technical",
        "sim": "technical",
        "cancellation": "cancellation",
        "other": "other",
    }
    for ticket, outcome in zip(tickets.itertuples(index=False), outcomes):
        result_rows.append({
            "ticket_id": ticket.ticket_id,
            "status": outcome["status"],
            "attempts": outcome["attempts"],
            "failure_reason": outcome["failure_reason"],
            "issue_type": outcome["issue_type"],
            "urgency": outcome["urgency"],
        })
        if outcome["status"] == "accepted":
            expected = category_map.get(ticket.category, "other")
            agreement.append(outcome["issue_type"] == expected)

    pd.DataFrame(
        result_rows,
        columns=["ticket_id", "status", "attempts", "failure_reason", "issue_type", "urgency"],
    ).to_csv(RESULTS_PATH, index=False)

    chars_before = int(tickets["text"].map(len).sum())
    chars_after = int(tickets["clean_text"].map(len).sum())
    reduction_pct = (chars_before - chars_after) / chars_before * 100 if chars_before else 0.0
    PROMPT_CLEANING_PATH.write_text(json.dumps({
        "chars_before": chars_before,
        "chars_after": chars_after,
        "reduction_pct": reduction_pct,
    }, indent=2) + "\n", encoding="utf-8")

    accepted_count = sum(outcome["status"] == "accepted" for outcome in outcomes)
    QUALITY_PATH.write_text(json.dumps({
        "accepted": accepted_count,
        "issue_type_agreement": sum(agreement) / len(agreement) if agreement else 0.0,
    }, indent=2) + "\n", encoding="utf-8")
    return tradeoff_rows, result_rows


def main():
    run_e1()


if __name__ == "__main__":
    main()
