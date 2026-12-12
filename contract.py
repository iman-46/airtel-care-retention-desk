"""Shared extraction contract, prompt builder, strict parser, and validator."""

import json
import math
import re


CONTRACT = {
    "reasoning": {"type": "string", "sentences": 1},
    "customer_name": {"type": "string", "nullable": True},
    "product": {"type": "string", "nullable": True},
    "issue_type": {
        "type": "string",
        "allowed": ["billing", "technical", "cancellation", "other"],
    },
    "urgency": {"type": "string", "allowed": ["urgent", "normal", "low"]},
    "refund_requested": {"type": "boolean"},
    "amount_inr": {"type": "number", "nullable": True},
}


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    parts = [
        "Write only valid JSON following this contract",
        json.dumps(CONTRACT, ensure_ascii=False, indent=2),
    ]
    if feedback:
        parts.append(feedback)
    parts.append(f"MESSAGE: {clean_for_prompt(text)}")
    return "\n\n".join(parts)


def _reject_json_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


def parse(raw):
    try:
        result = json.loads(raw, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError(f"parse: {exc}") from exc
    if not isinstance(result, dict):
        raise ValueError("parse: response must be a JSON object")
    return result


def check(result):
    problems = []
    if not isinstance(result, dict):
        return ["response must be a JSON object"]

    for field, rule in CONTRACT.items():
        if field not in result:
            problems.append(f"missing key: {field}")
            continue
        value = result[field]
        if value is None and rule.get("nullable", False):
            continue

        expected_type = rule["type"]
        if expected_type == "string":
            valid_type = isinstance(value, str)
        elif expected_type == "boolean":
            valid_type = isinstance(value, bool)
        elif expected_type == "number":
            valid_type = isinstance(value, (int, float)) and not isinstance(value, bool)
        else:
            valid_type = False
        if not valid_type:
            suffix = " or null" if rule.get("nullable", False) else ""
            problems.append(f"{field}: expected {expected_type}{suffix}")
            continue

        if expected_type == "number" and not math.isfinite(value):
            problems.append(f"{field}: expected a finite number")
        if "allowed" in rule and value not in rule["allowed"]:
            problems.append(f"{field}: value must be one of {rule['allowed']}")
        if "sentences" in rule:
            sentence_count = len(re.findall(r"[.!?](?:\s|$)", value))
            if sentence_count != rule["sentences"]:
                problems.append(f"{field}: expected one sentence")

    unexpected = [field for field in result if field not in CONTRACT]
    if unexpected:
        problems.append(f"unexpected keys: {', '.join(map(str, unexpected))}")
    return problems
