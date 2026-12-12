"""Part E5: build urgency-only and churn-risk-aware care queues."""

import json
from pathlib import Path

import pandas as pd


EXTRACTIONS_PATH = Path("outputs/extraction_results.csv")
TICKETS_PATH = Path("data/clean/tickets.csv")
CHURN_SCORES_PATH = Path("outputs/churn_scores.csv")
FEATURES_PATH = Path("outputs/subscriber_features.csv")
CHOSEN_THRESHOLD_PATH = Path("outputs/chosen_threshold.json")
QUEUE_PATH = Path("outputs/priority_queue.csv")
EVALUATION_PATH = Path("outputs/queue_evaluation.json")

URGENCY_ORDER = {"urgent": 0, "normal": 1, "low": 2}
RISK_ORDER = {"High": 0, "Medium": 1, "Low": 2}
QUEUE_COLUMNS = [
    "ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band",
    "churn_probability",
]


def _queue_churn_rate(queue, subscribers):
    distinct = queue[["subscriber_id"]].drop_duplicates()
    measured = distinct.merge(
        subscribers[["subscriber_id", "churned"]],
        on="subscriber_id",
        how="left",
        validate="one_to_one",
    )
    if measured["churned"].isna().any():
        raise ValueError("A queued subscriber is missing from the feature table")
    return int(len(measured)), float(measured["churned"].mean())


def build_queue_outputs(
    extractions_path=EXTRACTIONS_PATH,
    tickets_path=TICKETS_PATH,
    churn_scores_path=CHURN_SCORES_PATH,
    features_path=FEATURES_PATH,
    threshold_path=CHOSEN_THRESHOLD_PATH,
):
    extractions = pd.read_csv(extractions_path, dtype=str, keep_default_na=False)
    accepted = extractions.loc[extractions["status"] == "accepted"].copy()
    tickets = pd.read_csv(tickets_path, dtype=str, keep_default_na=False)
    churn_scores = pd.read_csv(churn_scores_path, dtype=str, keep_default_na=False)
    subscribers = pd.read_csv(features_path, dtype=str, keep_default_na=False)
    selected_threshold = float(
        json.loads(Path(threshold_path).read_text(encoding="utf-8"))["threshold"]
    )

    if len(accepted) != 293:
        raise ValueError(f"Expected 293 accepted extractions, found {len(accepted)}")
    if accepted["ticket_id"].duplicated().any():
        raise ValueError("Accepted extractions contain duplicate ticket_id values")

    joined = accepted.merge(
        tickets[["ticket_id", "subscriber_id", "created_at"]],
        on="ticket_id",
        how="left",
        validate="one_to_one",
    ).merge(
        churn_scores,
        on="subscriber_id",
        how="left",
        validate="many_to_one",
    )
    if joined[["created_at", "risk_band", "churn_probability"]].eq("").any().any():
        raise ValueError("An accepted ticket is missing ticket or subscriber score data")
    joined["churn_probability"] = joined["churn_probability"].astype(float)
    joined["urgency_rank"] = joined["urgency"].map(URGENCY_ORDER)
    joined["risk_rank"] = joined["risk_band"].map(RISK_ORDER)
    if joined[["urgency_rank", "risk_rank"]].isna().any().any():
        raise ValueError("Unexpected urgency or risk band in queue inputs")

    urgency_queue = joined.sort_values(
        ["urgency_rank", "created_at", "ticket_id"], kind="stable"
    ).head(25).copy()
    risk_queue = joined.sort_values(
        ["urgency_rank", "risk_rank", "created_at", "ticket_id"], kind="stable"
    ).head(25).copy()
    if len(urgency_queue) != 25 or len(risk_queue) != 25:
        raise ValueError("Each queue must contain exactly 25 tickets")

    subscribers["churned"] = subscribers["churned"].astype(int)
    base_churn_rate = float(subscribers["churned"].mean())
    urgency_distinct, urgency_rate = _queue_churn_rate(urgency_queue, subscribers)
    risk_distinct, risk_rate = _queue_churn_rate(risk_queue, subscribers)
    evaluation = {
        "base_churn_rate": base_churn_rate,
        "urgency_only_distinct_subscribers": urgency_distinct,
        "urgency_only_churn_rate": urgency_rate,
        "risk_aware_distinct_subscribers": risk_distinct,
        "risk_aware_churn_rate": risk_rate,
        "risk_aware_lift": risk_rate / base_churn_rate,
        "urgency_only_low_band_tickets": int(
            urgency_queue["risk_band"].eq("Low").sum()
        ),
    }

    QUEUE_PATH.parent.mkdir(parents=True, exist_ok=True)
    risk_queue[QUEUE_COLUMNS].to_csv(QUEUE_PATH, index=False)
    EVALUATION_PATH.write_text(
        json.dumps(evaluation, indent=2) + "\n", encoding="utf-8"
    )
    return selected_threshold, urgency_queue, risk_queue, evaluation


def main():
    threshold, urgency_queue, risk_queue, evaluation = build_queue_outputs()
    print(f"Chosen threshold: {threshold:.2f}")
    print("Urgency-only top 25:", urgency_queue[QUEUE_COLUMNS].to_dict(orient="records"))
    print("Risk-aware queue:", risk_queue[QUEUE_COLUMNS].to_dict(orient="records"))
    print("Queue evaluation:", evaluation)


if __name__ == "__main__":
    main()
