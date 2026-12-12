"""Part C Tasks 1-4: closed-ticket statistics, simulation and tests."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


TICKET_PATH = Path("data/clean/tickets.csv")
DESCRIPTIVES_PATH = Path("outputs/descriptives.csv")
OUTLIERS_PATH = Path("outputs/outliers.csv")
SAMPLING_PATH = Path("outputs/sampling.csv")
CLT_PATH = Path("outputs/clt.json")
HYPOTHESIS_TESTS_PATH = Path("outputs/hypothesis_tests.csv")
CONFIDENCE_INTERVALS_PATH = Path("outputs/confidence_intervals.csv")
ERROR_RATES_PATH = Path("outputs/error_rates.csv")
METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
ALPHA = 0.05


def closed_tickets(path=TICKET_PATH):
    """Return tickets with a non-empty, numeric resolution_hours value."""
    tickets = pd.read_csv(path, dtype=str, keep_default_na=False)
    closed = tickets.loc[tickets["resolution_hours"].str.strip().ne("")].copy()
    closed["resolution_hours"] = pd.to_numeric(
        closed["resolution_hours"], errors="raise"
    )
    return closed


def calculate_task1(closed):
    """Calculate descriptive statistics and the four specified outlier counts."""
    values = closed["resolution_hours"]
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1
    population_std = values.std(ddof=0)

    descriptive_rows = [
        ("n", int(values.count())),
        ("mean", values.mean()),
        ("median", values.median()),
        ("std_sample", values.std(ddof=1)),
        ("std_population", population_std),
        ("skew", values.skew()),
        ("q1", q1),
        ("q3", q3),
    ]
    outlier_rows = [
        ("IQR", multiplier, int((values > q3 + multiplier * iqr).sum()))
        for multiplier in (1.0, 1.5, 3.0)
    ]
    z_scores = (values - values.mean()) / population_std
    outlier_rows.append(("z_score", 3, int((z_scores.abs() > 3).sum())))
    return descriptive_rows, outlier_rows


def calculate_task2(closed):
    """Calculate the three required samples and the CLT simulation."""
    population_mean = closed["resolution_hours"].mean()
    population_city_shares = closed["city"].value_counts(normalize=True)
    samples = [
        ("srs", closed.sample(400, random_state=7)),
        (
            "stratified",
            closed.groupby("city", group_keys=False).sample(
                frac=400 / len(closed), random_state=7
            ),
        ),
        (
            "convenience",
            closed.sort_values(["city", "ticket_id"], kind="mergesort").head(400),
        ),
    ]
    sampling_rows = []
    for method, sample in samples:
        sample_city_shares = sample["city"].value_counts(normalize=True).reindex(
            population_city_shares.index, fill_value=0
        )
        city_tvd = 0.5 * (sample_city_shares - population_city_shares).abs().sum()
        sampling_rows.append({
            "method": method,
            "n": len(sample),
            "mean_error": abs(sample["resolution_hours"].mean() - population_mean),
            "city_tvd": city_tvd,
        })

    values = closed["resolution_hours"].to_numpy()
    rng = np.random.default_rng(42)
    sample_means = np.array([
        rng.choice(values, size=50, replace=True).mean()
        for _ in range(500)
    ])
    empirical_sd = float(np.std(sample_means, ddof=1))
    theoretical_se = float(values.std(ddof=0) / np.sqrt(50))
    clt_values = {
        "empirical_sd_of_means": empirical_sd,
        "theoretical_se": theoretical_se,
        "ratio": empirical_sd / theoretical_se,
        "skew_of_means": float(pd.Series(sample_means).skew()),
        "skew_of_population": float(closed["resolution_hours"].skew()),
    }
    return sampling_rows, clt_values


def calculate_task3(closed, agents_path="data/agents.csv"):
    """Calculate the five specified hypothesis tests at alpha 0.05."""
    values = closed["resolution_hours"].to_numpy(dtype=float)
    n = len(values)
    mean = np.mean(values)
    sample_std = np.std(values, ddof=1)
    t1_stat = (mean - 24) / (sample_std / np.sqrt(n))
    t1_df = n - 1
    t1_p = 2 * stats.t.sf(abs(t1_stat), t1_df)

    weekdays_mask = pd.to_datetime(closed["created_at"]).dt.dayofweek < 5
    weekday = closed.loc[weekdays_mask, "resolution_hours"].to_numpy(dtype=float)
    weekend = closed.loc[~weekdays_mask, "resolution_hours"].to_numpy(dtype=float)
    t2_stat = (
        (np.mean(weekday) - np.mean(weekend))
        / np.sqrt(
            np.var(weekday, ddof=1) / len(weekday)
            + np.var(weekend, ddof=1) / len(weekend)
        )
    )
    t2_df = len(weekday) + len(weekend) - 2
    t2_p = 2 * stats.t.sf(abs(t2_stat), t2_df)

    agents = pd.read_csv(agents_path)
    hours_before = pd.to_numeric(agents["hours_before"], errors="raise").to_numpy()
    hours_after = pd.to_numeric(agents["hours_after"], errors="raise").to_numpy()
    paired_differences = hours_before - hours_after
    t3_stat = np.mean(paired_differences) / (
        np.std(paired_differences, ddof=1) / np.sqrt(len(paired_differences))
    )
    t3_df = len(paired_differences) - 1
    t3_p = 2 * stats.t.sf(abs(t3_stat), t3_df)

    metro = closed.loc[closed["city"].isin(METRO_CITIES)]
    metro_groups = [
        metro.loc[metro["city"].eq(city), "resolution_hours"].to_numpy(dtype=float)
        for city in METRO_CITIES
    ]
    t4_stat, t4_p = stats.f_oneway(*metro_groups)
    t4_df = len(METRO_CITIES) - 1

    contingency = pd.crosstab(metro["city"], metro["channel"]).reindex(
        index=METRO_CITIES, fill_value=0
    )
    t5_stat, t5_p, t5_df, _ = stats.chi2_contingency(
        contingency.to_numpy(), correction=False
    )

    test_results = [
        ("T1", "One-sample t-test: closed-ticket mean resolution_hours = 24; two-sided",
         t1_stat, t1_df, t1_p),
        ("T2", "Two-sample t-test: weekday versus weekend closed-ticket resolution_hours",
         t2_stat, t2_df, t2_p),
        ("T3", "Paired t-test: agent hours_before minus hours_after; mean difference = 0",
         t3_stat, t3_df, t3_p),
        ("T4", "One-way ANOVA: mean resolution_hours across four metro cities",
         t4_stat, t4_df, t4_p),
        ("T5", "Chi-square independence: metro city and closed-ticket channel",
         t5_stat, t5_df, t5_p),
    ]
    return [
        {
            "test_id": test_id,
            "description": description,
            "statistic": float(statistic),
            "df": int(df),
            "p_value": float(p_value),
            "decision": "reject_H0" if p_value < ALPHA else "fail_to_reject_H0",
        }
        for test_id, description, statistic, df, p_value in test_results
    ]


def calculate_task4(closed):
    """Calculate metro-city t confidence intervals and simulated error rates."""
    confidence_rows = []
    for city in METRO_CITIES:
        values = closed.loc[
            closed["city"].eq(city), "resolution_hours"
        ].to_numpy(dtype=float)
        n = len(values)
        mean = np.mean(values)
        sample_std = np.std(values, ddof=1)
        critical = stats.t.ppf(0.975, n - 1)
        margin = critical * sample_std / np.sqrt(n)
        confidence_rows.append({
            "city": city,
            "n": n,
            "mean": mean,
            "ci_low": mean - margin,
            "ci_high": mean + margin,
        })

    population = closed["resolution_hours"].to_numpy(dtype=float)
    population_mean = np.mean(population)
    error_rows = []
    for true_mean, sample_size in [(24, 40), (28, 40), (24, 160), (28, 160)]:
        shifted_population = population - population_mean + true_mean
        rng = np.random.default_rng(11)
        critical = stats.t.ppf(0.975, sample_size - 1)
        rejected = 0
        for _ in range(2000):
            sample = rng.choice(shifted_population, size=sample_size, replace=True)
            statistic = (np.mean(sample) - 24) / (
                np.std(sample, ddof=1) / np.sqrt(sample_size)
            )
            rejected += abs(statistic) > critical
        error_rows.append({
            "true_mean": true_mean,
            "sample_size": sample_size,
            "rejection_rate": rejected / 2000,
        })
    return confidence_rows, error_rows


def main():
    closed = closed_tickets()
    descriptive_rows, outlier_rows = calculate_task1(closed)
    Path("outputs").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(descriptive_rows, columns=["metric", "value"]).to_csv(
        DESCRIPTIVES_PATH, index=False
    )
    pd.DataFrame(outlier_rows, columns=["method", "parameter", "count"]).to_csv(
        OUTLIERS_PATH, index=False
    )
    sampling_rows, clt_values = calculate_task2(closed)
    pd.DataFrame(
        sampling_rows, columns=["method", "n", "mean_error", "city_tvd"]
    ).to_csv(SAMPLING_PATH, index=False)
    with open(CLT_PATH, "w", encoding="utf-8") as stream:
        json.dump(clt_values, stream, indent=2)
        stream.write("\n")
    hypothesis_results = calculate_task3(closed)
    pd.DataFrame(
        hypothesis_results,
        columns=["test_id", "description", "statistic", "df", "p_value", "decision"],
    ).to_csv(HYPOTHESIS_TESTS_PATH, index=False)
    confidence_rows, error_rows = calculate_task4(closed)
    pd.DataFrame(
        confidence_rows,
        columns=["city", "n", "mean", "ci_low", "ci_high"],
    ).to_csv(CONFIDENCE_INTERVALS_PATH, index=False)
    pd.DataFrame(
        error_rows,
        columns=["true_mean", "sample_size", "rejection_rate"],
    ).to_csv(ERROR_RATES_PATH, index=False)
    print("Closed tickets:", len(closed))
    print("Descriptives:", descriptive_rows)
    print("Outliers:", outlier_rows)
    print("Sampling:", sampling_rows)
    print("CLT:", clt_values)
    print("Hypothesis tests:", hypothesis_results)
    print("Confidence intervals:", confidence_rows)
    print("Error rates:", error_rows)


if __name__ == "__main__":
    main()
