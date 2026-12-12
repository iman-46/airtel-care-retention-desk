"""Audit and clean subscriber exports for Part A."""

import hashlib
import json
import os
import random
import re
from pathlib import Path

import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all
from schema_check import read_subscribers, write_validation_report


AUDIT_CHECKS = [
    "rows",
    "exact_duplicate_rows",
    "key_duplicate_rows_after_exact",
    "missing_tenure_months",
    "missing_monthly_charges_inr",
    "missing_support_calls_30d",
    "missing_plan_id",
    "contract_distinct_raw",
    "city_distinct_raw",
    "tenure_out_of_range",
    "monthly_charges_not_positive",
    "billing_total_mismatch",
    "unparseable_signup_date",
    "unknown_plan_id",
]

OUTPUT_COLUMNS = [
    "subscriber_id",
    "name",
    "phone",
    "city",
    "plan_id",
    "contract",
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "signup_date",
    "cancellation_reason",
    "retention_offer_declined",
    "churned",
    "tenure_months_imputed",
    "monthly_charges_inr_imputed",
    "support_calls_30d_imputed",
    "billing_mismatch",
    "signup_date_invalid",
]

TICKET_COLUMNS = [
    "ticket_id",
    "subscriber_id",
    "created_at",
    "category",
    "channel",
    "priority",
    "city",
    "agent_id",
    "resolution_hours",
    "text",
]

USAGE_COLUMNS = ["subscriber_id", "month", "data_gb"]

MISSING_TOKENS = {"", "NA", "null", "None"}


def read_csv_strings(path):
    """Read a CSV without pandas converting blanks or placeholders to NaN."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _is_missing(value):
    return str(value).strip() in MISSING_TOKENS


def audit_subscribers(raw, valid_plan_ids):
    """Calculate the 14 raw-export audit checks in the required order."""
    audit = raw.copy()

    def missing_count(column):
        return int(audit[column].map(_is_missing).sum())

    exact_duplicates = int(audit.duplicated().sum())
    after_exact = audit.drop_duplicates(keep="first")

    tenure = pd.to_numeric(audit["tenure_months"], errors="coerce")
    charges = pd.to_numeric(audit["monthly_charges_inr"], errors="coerce")
    billed = pd.to_numeric(audit["total_billed_inr"], errors="coerce")
    tenure_in_range = tenure.between(1, 72, inclusive="both")
    positive_charges = charges > 0
    billing_mismatch = (
        tenure_in_range
        & positive_charges
        & (billed != tenure * charges)
    )
    parsed_dates = pd.to_datetime(audit["signup_date"], errors="coerce")
    nonempty_plan = ~audit["plan_id"].map(_is_missing)

    values = {
        "rows": len(audit),
        "exact_duplicate_rows": exact_duplicates,
        "key_duplicate_rows_after_exact": int(
            after_exact.duplicated(subset=["subscriber_id"]).sum()
        ),
        "missing_tenure_months": missing_count("tenure_months"),
        "missing_monthly_charges_inr": missing_count("monthly_charges_inr"),
        "missing_support_calls_30d": missing_count("support_calls_30d"),
        "missing_plan_id": missing_count("plan_id"),
        "contract_distinct_raw": int(audit["contract"].nunique(dropna=False)),
        "city_distinct_raw": int(audit["city"].nunique(dropna=False)),
        "tenure_out_of_range": int(
            (tenure.notna() & ~tenure_in_range).sum()
        ),
        "monthly_charges_not_positive": int(
            (charges.notna() & ~positive_charges).sum()
        ),
        "billing_total_mismatch": int(billing_mismatch.sum()),
        "unparseable_signup_date": int(parsed_dates.isna().sum()),
        "unknown_plan_id": int(
            (
                nonempty_plan
                & ~audit["plan_id"].isin(valid_plan_ids)
            ).sum()
        ),
    }
    return [{"check": check, "value": values[check]} for check in AUDIT_CHECKS]


def write_audit_report(audit_rows, path="outputs/audit_report.csv"):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    pd.DataFrame(audit_rows, columns=["check", "value"]).to_csv(path, index=False)


def clean_subscribers(raw, valid_plan_ids):
    """Return cleaned subscribers and subscriber rejections from a raw copy."""
    frame = raw.copy()
    original_columns = list(frame.columns)
    frame["__source_order"] = range(len(frame))

    # Rule 1: trim every column and collapse repeated inner whitespace.
    for column in original_columns:
        values = frame[column].astype("string").str.strip()
        frame[column] = values.str.replace(r"\s+", " ", regex=True)

    # Rule 2: normalize placeholder tokens; an empty cancellation reason is valid.
    for column in original_columns:
        values = frame[column].astype("string")
        tokens = {"NA", "null", "None"} if column == "cancellation_reason" else MISSING_TOKENS
        frame.loc[values.isin(tokens), column] = pd.NA

    # Rule 3: normalize the selected text fields.
    frame["name"] = frame["name"].str.title()
    frame["phone"] = frame["phone"].map(
        lambda value: re.sub(r"\D", "", value)[-10:] if pd.notna(value) else pd.NA
    )
    frame["contract"] = (
        frame["contract"]
        .str.lower()
        .str.replace(" ", "-", regex=False)
        .replace({"mnth-to-month": "month-to-month"})
    )
    frame["city"] = frame["city"].str.title()

    # Rule 4: exact duplicates first, then latest keyed record (later row wins ties).
    frame = frame.drop_duplicates(subset=original_columns, keep="first").copy()
    exact_duplicates_dropped = len(raw) - len(frame)
    before_key_dedup = len(frame)
    frame = frame.sort_values(
        ["last_updated", "__source_order"],
        kind="mergesort",
        na_position="first",
    )
    frame = frame.drop_duplicates(subset=["subscriber_id"], keep="last").copy()
    stale_key_duplicates_dropped = before_key_dedup - len(frame)

    # Rule 5: reject rows with a missing or unknown plan.
    missing_plan = frame["plan_id"].isna()
    unknown_plan = frame["plan_id"].notna() & ~frame["plan_id"].isin(valid_plan_ids)
    rejected = frame.loc[missing_plan | unknown_plan].copy()
    rejected["reason"] = "unknown_plan_id"
    rejected.loc[missing_plan, "reason"] = "missing_plan_id"
    frame = frame.loc[~(missing_plan | unknown_plan)].copy()

    # Rule 6: convert numeric fields and invalidate impossible tenure/charges.
    numeric_columns = [
        "tenure_months",
        "monthly_charges_inr",
        "total_billed_inr",
        "support_calls_30d",
        "retention_offer_declined",
        "churned",
    ]
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    tenure_invalid = frame["tenure_months"].isna() | ~frame["tenure_months"].between(
        1, 72, inclusive="both"
    )
    charges_invalid = frame["monthly_charges_inr"].isna() | (
        frame["monthly_charges_inr"] <= 0
    )
    support_calls_missing = frame["support_calls_30d"].isna()
    frame.loc[tenure_invalid, "tenure_months"] = pd.NA
    frame.loc[charges_invalid, "monthly_charges_inr"] = pd.NA

    # Rule 7: impute medians and retain flags for all values imputed.
    frame["tenure_months_imputed"] = tenure_invalid.astype(bool)
    frame["monthly_charges_inr_imputed"] = charges_invalid.astype(bool)
    frame["support_calls_30d_imputed"] = support_calls_missing.astype(bool)

    tenure_median = frame["tenure_months"].median()
    calls_median = frame["support_calls_30d"].median()
    frame["tenure_months"] = frame["tenure_months"].fillna(tenure_median)
    frame["support_calls_30d"] = frame["support_calls_30d"].fillna(calls_median)

    plan_medians = frame.groupby("plan_id")["monthly_charges_inr"].transform("median")
    frame["monthly_charges_inr"] = frame["monthly_charges_inr"].fillna(plan_medians)

    # Rule 8: parse dates; invalid dates are represented by empty strings and a flag.
    signup_dates = pd.to_datetime(frame["signup_date"], errors="coerce")
    frame["signup_date_invalid"] = signup_dates.isna().astype(bool)
    frame["signup_date"] = signup_dates.dt.strftime("%Y-%m-%d").fillna("")

    # Rule 9: flag billed-total mismatches only when neither input was imputed.
    frame["billing_mismatch"] = (
        ~frame["tenure_months_imputed"]
        & ~frame["monthly_charges_inr_imputed"]
        & (frame["total_billed_inr"] != frame["tenure_months"] * frame["monthly_charges_inr"])
    ).astype(bool)

    # Rule 10: deterministic order and the specified output schema and integer types.
    frame = frame.sort_values("subscriber_id", kind="mergesort").reset_index(drop=True)
    for column in (
        "tenure_months",
        "support_calls_30d",
        "retention_offer_declined",
        "churned",
    ):
        frame[column] = frame[column].astype(int)
    frame["cancellation_reason"] = frame["cancellation_reason"].fillna("")
    frame = frame[OUTPUT_COLUMNS]

    counts = {
        "exact_duplicates_dropped": exact_duplicates_dropped,
        "stale_key_duplicates_dropped": stale_key_duplicates_dropped,
        "rejected_subscribers": len(rejected),
        "imputed_tenure_months": int(frame["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(frame["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(frame["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(frame["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(frame["signup_date_invalid"].sum()),
        "subscribers_out": len(frame),
    }
    return frame, rejected, counts


def clean_tickets(ticket_rows, valid_subscriber_ids):
    """Remove orphan tickets, parse timestamps and preserve open tickets."""
    frame = pd.DataFrame.from_records(ticket_rows, columns=TICKET_COLUMNS)
    orphan_mask = ~frame["subscriber_id"].isin(valid_subscriber_ids)
    rejected = frame.loc[orphan_mask, ["ticket_id", "subscriber_id"]].copy()
    rejected_rows = [
        {
            "entity": "ticket",
            "record_id": row.ticket_id,
            "reason": "orphan_subscriber",
        }
        for row in rejected.itertuples(index=False)
    ]
    frame = frame.loc[~orphan_mask].copy()

    parsed_created_at = pd.to_datetime(frame["created_at"], errors="coerce")
    frame["created_at"] = parsed_created_at.dt.strftime("%Y-%m-%dT%H:%M:%S").fillna("")

    resolution = pd.to_numeric(frame["resolution_hours"], errors="coerce")
    frame["resolution_hours"] = resolution.astype(object).where(resolution.notna(), "")
    frame = frame.sort_values("ticket_id", kind="mergesort").reset_index(drop=True)
    return frame[TICKET_COLUMNS], rejected_rows


def clean_monthly_usage(path, valid_subscriber_ids):
    """Drop usage rows for rejected subscribers and retain the source columns."""
    usage = read_csv_strings(path)
    orphan_mask = ~usage["subscriber_id"].isin(valid_subscriber_ids)
    rejected = usage.loc[orphan_mask, USAGE_COLUMNS].copy()
    rejected_rows = [
        {
            "entity": "monthly_usage",
            "record_id": f"{row.subscriber_id}|{row.month}",
            "reason": "orphan_subscriber",
        }
        for row in rejected.itertuples(index=False)
    ]
    cleaned = usage.loc[~orphan_mask, USAGE_COLUMNS].copy()
    cleaned = cleaned.sort_values(
        ["subscriber_id", "month"], kind="mergesort"
    ).reset_index(drop=True)
    return cleaned, rejected_rows


def run_imputation_experiment(cleaned_subscribers, path="outputs/imputation_experiment.csv"):
    """Compare charge imputations on a deterministic holdout of valid raw charges."""
    eligible = cleaned_subscribers.loc[
        ~cleaned_subscribers["monthly_charges_inr_imputed"].astype(bool),
        ["subscriber_id", "plan_id", "monthly_charges_inr"],
    ].copy()
    eligible["monthly_charges_inr"] = pd.to_numeric(
        eligible["monthly_charges_inr"], errors="raise"
    )
    eligible = eligible.sort_values("subscriber_id", kind="mergesort").reset_index(
        drop=True
    )

    rng = random.Random(7)
    held_out_positions = rng.sample(range(len(eligible)), 200)
    holdout_mask = pd.Series(False, index=eligible.index)
    holdout_mask.loc[held_out_positions] = True
    training = eligible.loc[~holdout_mask]
    held_out = eligible.loc[holdout_mask]
    actual = held_out["monthly_charges_inr"]

    global_mean = training["monthly_charges_inr"].mean()
    global_median = training["monthly_charges_inr"].median()
    plan_medians = training.groupby("plan_id")["monthly_charges_inr"].median()
    plan_predictions = held_out["plan_id"].map(plan_medians)
    if plan_predictions.isna().any():
        raise ValueError("A held-out plan has no remaining rows for plan_median")

    results = [
        ("global_mean", round(float((actual - global_mean).abs().mean()), 2)),
        ("global_median", round(float((actual - global_median).abs().mean()), 2)),
        ("plan_median", round(float((actual - plan_predictions).abs().mean()), 2)),
    ]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    pd.DataFrame(results, columns=["strategy", "mae_inr"]).to_csv(path, index=False)
    return results


def _write_clean_subscribers(frame, path="data/clean/subscribers.csv"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    frame.to_csv(path, index=False, na_rep="")
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_rejected_rows(rows, path="outputs/rejected_rows.csv"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame(rows, columns=["entity", "record_id", "reason"]).to_csv(
        path, index=False
    )


def _write_clean_log(log, path="outputs/clean_log.json"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(log, stream, indent=2)
        stream.write("\n")


def main():
    raw = read_csv_strings("data/raw_subscribers.csv")
    plans = read_csv_strings("data/plans.csv")
    valid_plan_ids = set(plans["plan_id"])

    audit_rows = audit_subscribers(raw, valid_plan_ids)
    write_audit_report(audit_rows)

    os.makedirs("data/clean", exist_ok=True)
    cleaned, rejected_subscribers, cleaning_counts = clean_subscribers(raw, valid_plan_ids)
    sha256_run1 = _write_clean_subscribers(cleaned)

    # Start the second full cleaning run from fresh reads of the original raw inputs.
    raw_run2 = read_csv_strings("data/raw_subscribers.csv")
    plans_run2 = read_csv_strings("data/plans.csv")
    valid_plan_ids_run2 = set(plans_run2["plan_id"])
    cleaned, rejected_subscribers_2, cleaning_counts_2 = clean_subscribers(
        raw_run2, valid_plan_ids_run2
    )
    sha256_run2 = _write_clean_subscribers(cleaned)
    if sha256_run1 != sha256_run2:
        raise RuntimeError("Subscriber cleaning is not repeatable: output hashes differ")
    if cleaning_counts != cleaning_counts_2:
        raise RuntimeError("Subscriber cleaning counts changed between full runs")

    raw_records = read_subscribers("data/raw_subscribers.csv")
    clean_records = read_subscribers("data/clean/subscribers.csv")
    write_validation_report(raw_records, clean_records)

    ticket_rows, _ = fetch_all(MockTicketAPI(), sleep=lambda seconds: None)
    clean_ticket_rows, rejected_tickets = clean_tickets(
        ticket_rows, set(cleaned["subscriber_id"])
    )
    clean_ticket_rows.to_csv(
        "data/clean/tickets.csv", index=False, na_rep=""
    )

    clean_usage_rows, rejected_usage = clean_monthly_usage(
        "data/monthly_usage.csv", set(cleaned["subscriber_id"])
    )
    clean_usage_rows.to_csv(
        "data/clean/monthly_usage.csv", index=False, na_rep=""
    )

    imputation_results = run_imputation_experiment(cleaned)

    subscriber_rejections = [
        {
            "entity": "subscriber",
            "record_id": str(row.subscriber_id),
            "reason": str(row.reason),
        }
        for row in rejected_subscribers.itertuples(index=False)
    ]
    rejected_rows = (
        subscriber_rejections + rejected_tickets + rejected_usage
    )
    _write_rejected_rows(rejected_rows)

    clean_log = {
        **cleaning_counts,
        "tickets_out": len(clean_ticket_rows),
        "usage_rows_out": len(clean_usage_rows),
        "rejected_tickets": len(rejected_tickets),
        "rejected_usage_rows": len(rejected_usage),
        "sha256_run1": sha256_run1,
        "sha256_run2": sha256_run2,
    }
    _write_clean_log(clean_log)

    print("Audit report:", audit_rows)
    print("Subscriber cleaning counts:", cleaning_counts)
    print("Ticket rows out:", len(clean_ticket_rows))
    print("Monthly usage rows out:", len(clean_usage_rows))
    print("Rejected ticket rows:", len(rejected_tickets))
    print("Rejected monthly usage rows:", len(rejected_usage))
    print("Imputation experiment:", imputation_results)


if __name__ == "__main__":
    main()
