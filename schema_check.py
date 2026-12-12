"""Validate subscriber records against the capstone's declared schema."""

import csv
import os
from collections import Counter


SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {
        "type": "str",
        "required": True,
        "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"],
    },
    "contract": {
        "type": "str",
        "required": True,
        "allowed": ["month-to-month", "one-year", "two-year"],
    },
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {
        "type": "float",
        "required": True,
        "min": 1,
        "max": 3000,
    },
    "support_calls_30d": {
        "type": "int",
        "required": True,
        "min": 0,
        "max": 20,
    },
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING_VALUES = {"", "NA", "null", "None"}
RULE_ORDER = ("required", "type", "min", "max", "allowed")


def safe_int(value):
    """Return an integer conversion, or None when conversion fails."""
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def safe_float(value):
    """Return a float conversion, or None when conversion fails."""
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _is_missing(value):
    if value is None:
        return True
    return isinstance(value, str) and value.strip() in MISSING_VALUES


def validate_record(record, schema):
    """Return (field, rule) violations without normalizing the supplied record."""
    violations = []

    for field, rules in schema.items():
        value = record.get(field)

        if rules.get("required") and _is_missing(value):
            violations.append((field, "required"))
            continue

        checked_value = value
        value_type = rules.get("type")
        if value_type == "int":
            checked_value = safe_int(value)
            if checked_value is None:
                violations.append((field, "type"))
                continue
        elif value_type == "float":
            checked_value = safe_float(value)
            if checked_value is None:
                violations.append((field, "type"))
                continue
        elif value_type == "str" and not isinstance(value, str):
            violations.append((field, "type"))
            continue

        if "min" in rules and checked_value < rules["min"]:
            violations.append((field, "min"))
        if "max" in rules and checked_value > rules["max"]:
            violations.append((field, "max"))
        if "allowed" in rules and value not in rules["allowed"]:
            violations.append((field, "allowed"))

    return violations


def _stage_rows(records, stage):
    violations_by_field_rule = Counter()
    rows_with_any_violation = 0

    for record in records:
        violations = validate_record(record, SCHEMA)
        if violations:
            rows_with_any_violation += 1
        violations_by_field_rule.update(violations)

    report_rows = []
    for field, rules in SCHEMA.items():
        for rule in RULE_ORDER:
            count = violations_by_field_rule.get((field, rule), 0)
            if count:
                report_rows.append(
                    {
                        "stage": stage,
                        "field": field,
                        "rule": rule,
                        "violations": count,
                    }
                )
    report_rows.append(
        {
            "stage": stage,
            "field": "ALL",
            "rule": "rows_with_any_violation",
            "violations": rows_with_any_violation,
        }
    )
    return report_rows


def write_validation_report(raw_records, clean_records=None, output_path="outputs/validation_report.csv"):
    """Write raw results and, when supplied, cleaned-record results."""
    report_rows = _stage_rows(raw_records, "raw")
    if clean_records is not None:
        report_rows.extend(_stage_rows(clean_records, "clean"))

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["stage", "field", "rule", "violations"],
        )
        writer.writeheader()
        writer.writerows(report_rows)
    return report_rows


def read_subscribers(path="data/raw_subscribers.csv"):
    """Read CSV strings while preserving empty cells and placeholder text."""
    with open(path, newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main():
    raw_records = read_subscribers()
    write_validation_report(raw_records)
    print(f"Validated {len(raw_records)} raw subscriber rows")


if __name__ == "__main__":
    main()
