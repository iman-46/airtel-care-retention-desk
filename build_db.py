"""Build data/care.db from the generated and Part A cleaned CSV files."""

import csv
import os
import sqlite3
from pathlib import Path


DATABASE = Path("data/care.db")
SCHEMA = Path("schema.sql")

LOAD_ORDER = [
    ("plans", "data/plans.csv", [
        "plan_id", "plan_name", "line", "monthly_price_inr", "data_cap_gb",
    ]),
    ("agents", "data/agents.csv", [
        "agent_id", "agent_name", "city", "hours_before", "hours_after",
    ]),
    ("subscribers", "data/clean/subscribers.csv", [
        "subscriber_id", "name", "phone", "city", "plan_id", "contract",
        "tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
        "signup_date", "cancellation_reason", "retention_offer_declined", "churned",
    ]),
    ("tickets", "data/clean/tickets.csv", [
        "ticket_id", "subscriber_id", "created_at", "category", "channel",
        "priority", "city", "agent_id", "resolution_hours", "text",
    ]),
    ("monthly_usage", "data/clean/monthly_usage.csv", [
        "subscriber_id", "month", "data_gb",
    ]),
]

INTEGER_FIELDS = {
    "data_cap_gb", "tenure_months", "support_calls_30d",
    "retention_offer_declined", "churned", "autopay",
}
REAL_FIELDS = {"monthly_price_inr", "monthly_charges_inr", "hours_before",
               "hours_after", "resolution_hours", "data_gb"}


def _load_csv_rows(path, columns):
    with open(path, newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not set(columns).issubset(reader.fieldnames):
            raise ValueError(f"{path} is missing required columns: {columns}")
        return [
            tuple(_convert(column, row[column]) for column in columns)
            for row in reader
        ]


def _convert(column, value):
    if value == "" and column in {"signup_date", "cancellation_reason", "resolution_hours"}:
        return None
    if column == "autopay":
        if value not in {"Yes", "No"}:
            raise ValueError(f"Unexpected autopay value: {value!r}")
        return 1 if value == "Yes" else 0
    if column in INTEGER_FIELDS:
        return int(value)
    if column in REAL_FIELDS:
        return float(value)
    return value


def _insert_rows(connection, table, columns, rows):
    placeholders = ", ".join("?" for _ in columns)
    names = ", ".join(f'"{column}"' for column in columns)
    connection.executemany(
        f'INSERT INTO "{table}" ({names}) VALUES ({placeholders})', rows
    )


def _unique_test_phone(connection):
    candidate = 9999999999
    while connection.execute(
        "SELECT 1 FROM subscribers WHERE phone = ?", (str(candidate),)
    ).fetchone():
        candidate -= 1
    return str(candidate)


def _subscriber_insert(connection, test_id, *, name="Constraint Test", phone=None,
                       plan_id="P01", include_defaults=True):
    columns = [
        "subscriber_id", "name", "phone", "city", "plan_id", "contract",
        "tenure_months", "monthly_charges_inr",
    ]
    values = [
        test_id, name, phone or _unique_test_phone(connection), "Delhi", plan_id,
        "month-to-month", 12, 299.0,
    ]
    if include_defaults:
        columns.append("support_calls_30d")
        values.append(0)
    columns.extend([
        "autopay", "signup_date", "cancellation_reason",
        "retention_offer_declined", "churned",
    ])
    values.extend([0, None, None, 0, 0])
    quoted_columns = ", ".join(f'"{column}"' for column in columns)
    placeholders = ", ".join("?" for _ in columns)
    connection.execute(
        f'INSERT INTO subscribers ({quoted_columns}) VALUES ({placeholders})',
        values,
    )


def _run_insert_test(connection, test_name, insert_sql, values, expected_message):
    savepoint = f"constraint_{test_name}"
    connection.execute(f"SAVEPOINT {savepoint}")
    raised = False
    message = ""
    try:
        try:
            connection.execute(insert_sql, values)
        except sqlite3.IntegrityError as error:
            raised = True
            message = str(error)
    finally:
        connection.execute(f"ROLLBACK TO {savepoint}")
        connection.execute(f"RELEASE {savepoint}")
    if not raised or expected_message not in message:
        raise AssertionError(
            f"{test_name} expected IntegrityError containing "
            f"{expected_message!r}, got raised={raised}, message={message!r}"
        )
    return {"test": test_name, "raised": True, "message": message}


def _run_defaults_test(connection):
    savepoint = "constraint_defaults"
    connection.execute(f"SAVEPOINT {savepoint}")
    raised = False
    message = ""
    try:
        _subscriber_insert(
            connection, "S_TEST_DEFAULTS", include_defaults=False
        )
        country, support_calls = connection.execute(
            "SELECT country, support_calls_30d FROM subscribers "
            "WHERE subscriber_id = ?",
            ("S_TEST_DEFAULTS",),
        ).fetchone()
        message = f"country={country};support_calls_30d={support_calls}"
    except sqlite3.IntegrityError as error:
        raised = True
        message = str(error)
    finally:
        connection.execute(f"ROLLBACK TO {savepoint}")
        connection.execute(f"RELEASE {savepoint}")
    if raised or message != "country=India;support_calls_30d=0":
        raise AssertionError(
            "defaults expected country=India;support_calls_30d=0 with no error, "
            f"got raised={raised}, message={message!r}"
        )
    return {"test": "defaults", "raised": False, "message": message}


def run_constraint_tests(connection):
    existing_phone = connection.execute(
        "SELECT phone FROM subscribers ORDER BY subscriber_id LIMIT 1"
    ).fetchone()[0]
    user_columns = (
        "subscriber_id, name, phone, city, plan_id, contract, tenure_months, "
        "monthly_charges_inr, support_calls_30d, autopay, signup_date, "
        "cancellation_reason, retention_offer_declined, churned"
    )
    user_placeholders = ", ".join("?" for _ in range(14))
    ticket_columns = (
        "ticket_id, subscriber_id, created_at, category, channel, priority, "
        "city, agent_id, resolution_hours, text"
    )
    ticket_placeholders = ", ".join("?" for _ in range(10))
    tests = [
        ("fk_unknown_plan", f"INSERT INTO subscribers ({user_columns}) VALUES ({user_placeholders})",
         ("S_TEST_BAD_PLAN", "Constraint Test", _unique_test_phone(connection), "Delhi", "P99",
          "month-to-month", 12, 299.0, 0, 0, None, None, 0, 0),
         "FOREIGN KEY constraint failed"),
        ("pk_duplicate", f"INSERT INTO subscribers ({user_columns}) VALUES ({user_placeholders})",
         ("S0001", "Constraint Test", _unique_test_phone(connection), "Delhi", "P01",
          "month-to-month", 12, 299.0, 0, 0, None, None, 0, 0),
         "UNIQUE constraint failed: subscribers.subscriber_id"),
        ("unique_phone", f"INSERT INTO subscribers ({user_columns}) VALUES ({user_placeholders})",
         ("S_TEST_BAD_PHONE", "Constraint Test", existing_phone, "Delhi", "P01",
          "month-to-month", 12, 299.0, 0, 0, None, None, 0, 0),
         "UNIQUE constraint failed: subscribers.phone"),
        ("not_null_name", f"INSERT INTO subscribers ({user_columns}) VALUES ({user_placeholders})",
         ("S_TEST_NULL_NAME", None, _unique_test_phone(connection), "Delhi", "P01",
          "month-to-month", 12, 299.0, 0, 0, None, None, 0, 0),
         "NOT NULL constraint failed: subscribers.name"),
        ("fk_unknown_subscriber", f"INSERT INTO tickets ({ticket_columns}) VALUES ({ticket_placeholders})",
         ("T_TEST_BAD_SUBSCRIBER", "S9999", "2026-10-31T12:00:00", "billing", "call",
          "Low", "Delhi", "A01", 1.0, "Constraint test ticket"),
         "FOREIGN KEY constraint failed"),
    ]
    results = [
        _run_insert_test(connection, name, sql, values, expected_message)
        for name, sql, values, expected_message in tests
    ]
    results.append(_run_defaults_test(connection))
    return results


def _write_constraint_tests(results):
    with open("outputs/constraint_tests.csv", "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["test", "raised", "message"], lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(results)


def build_database():
    os.makedirs(DATABASE.parent, exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    DATABASE.unlink(missing_ok=True)

    connection = sqlite3.connect(DATABASE)
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        if connection.execute("PRAGMA foreign_keys").fetchone()[0] != 1:
            raise RuntimeError("SQLite foreign-key enforcement could not be enabled")
        connection.executescript(SCHEMA.read_text(encoding="utf-8"))

        for table, csv_path, columns in LOAD_ORDER:
            rows = _load_csv_rows(csv_path, columns)
            _insert_rows(connection, table, columns, rows)
        connection.commit()

        counts_before_tests = [
            (table, connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])
            for table, _, _ in LOAD_ORDER
        ]
        constraint_results = run_constraint_tests(connection)
        counts = [
            (table, connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])
            for table, _, _ in LOAD_ORDER
        ]
        if counts != counts_before_tests:
            raise RuntimeError(
                f"Constraint tests changed table counts: {counts_before_tests} -> {counts}"
            )

        foreign_key_issues = connection.execute("PRAGMA foreign_key_check").fetchall()
        integrity_results = [row[0] for row in connection.execute(
            "PRAGMA integrity_check"
        ).fetchall()]
        if foreign_key_issues:
            raise RuntimeError(f"Foreign-key violations found: {foreign_key_issues}")
        if integrity_results != ["ok"]:
            raise RuntimeError(f"SQLite integrity check failed: {integrity_results}")

    finally:
        connection.close()

    with open("outputs/db_counts.csv", "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["table", "rows"])
        writer.writerows(counts)
    _write_constraint_tests(constraint_results)

    print("Database:", DATABASE)
    print("Counts:", counts)
    print("Constraint tests:", constraint_results)
    print("Foreign-key check:", foreign_key_issues)
    print("Integrity check:", integrity_results)


if __name__ == "__main__":
    build_database()
