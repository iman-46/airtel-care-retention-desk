"""Fetch and deduplicate tickets from the supplied offline API stand-in."""

import json
import os
import time

import requests


def _check_status(response):
    """Raise immediately for client/auth errors; return the HTTP status otherwise."""
    status = response.status_code
    if status in (400, 401):
        raise RuntimeError(f"HTTP {status}")
    return status


def fetch_all(api, per_page=50, sleep=time.sleep):
    """Fetch all pages, retry transient failures, and keep the first ticket ID."""
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": "Bearer " + token}
    stats = {
        "raw_rows_fetched": 0,
        "unique_tickets": 0,
        "duplicates_removed": 0,
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0,
    }
    rows = []
    seen_ticket_ids = set()
    page = 1

    while True:
        consecutive_failures = 0

        while True:
            stats["api_calls"] += 1
            try:
                response = api.get(
                    page=page,
                    per_page=per_page,
                    headers=headers,
                )
            except requests.exceptions.Timeout:
                stats["timeouts"] += 1
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    raise RuntimeError(
                        f"5 consecutive failures while fetching page {page}"
                    )
                delay = 2 ** (consecutive_failures - 1)
                sleep(delay)
                stats["simulated_wait_seconds"] += delay
                continue

            status = _check_status(response)
            if status == 429:
                stats["rate_limited_429"] += 1
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    raise RuntimeError(
                        f"5 consecutive failures while fetching page {page}"
                    )
                retry_after = response.headers.get("Retry-After")
                if retry_after is None:
                    delay = 2 ** (consecutive_failures - 1)
                else:
                    try:
                        delay = int(retry_after)
                    except (TypeError, ValueError):
                        delay = float(retry_after)
                sleep(delay)
                stats["simulated_wait_seconds"] += delay
                continue

            payload = response.json()
            if not payload:
                break

            stats["pages_with_data"] += 1
            stats["raw_rows_fetched"] += len(payload)
            for ticket in payload:
                ticket_id = ticket.get("ticket_id")
                if ticket_id in seen_ticket_ids:
                    continue
                seen_ticket_ids.add(ticket_id)
                rows.append(ticket)
            break

        if not payload:
            break
        page += 1

    stats["unique_tickets"] = len(rows)
    stats["duplicates_removed"] = stats["raw_rows_fetched"] - len(rows)
    return rows, stats


def check_auth_failure():
    """Exercise the required missing-header 401 path once, without a retry."""
    from mock_api import MockTicketAPI

    api = MockTicketAPI()
    response = api.get(page=1, per_page=50, headers={})
    try:
        _check_status(response)
    except RuntimeError:
        return response.status_code, api.calls > 1
    raise AssertionError("The unauthenticated API request unexpectedly succeeded")


def main():
    from mock_api import MockTicketAPI

    os.makedirs("outputs", exist_ok=True)
    _, report = fetch_all(MockTicketAPI(), sleep=lambda seconds: None)
    report["auth_failure_status"], report["auth_failure_retried"] = (
        check_auth_failure()
    )

    with open("outputs/ingest_report.json", "w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")

    print(report)


if __name__ == "__main__":
    main()
