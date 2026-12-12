"""Matplotlib charts for Part C Task 5. Figures are returned, never saved."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def _closed_resolution(tickets):
    """Select closed tickets and coerce their resolution times to numeric values."""
    resolution = pd.to_numeric(tickets["resolution_hours"], errors="coerce")
    return tickets.loc[resolution.notna()].assign(resolution_hours=resolution.dropna())


def chart_city_bar(tickets):
    """Plot mean closed-ticket resolution hours for the four metro cities."""
    closed = _closed_resolution(tickets)
    means = (
        closed.loc[closed["city"].isin(METRO_CITIES)]
        .groupby("city")["resolution_hours"]
        .mean()
        .reindex(METRO_CITIES)
    )
    figure, axis = plt.subplots(figsize=(8, 5))
    bars = axis.bar(means.index, means.values, color="#d71920")
    axis.set_ylim(bottom=0)
    axis.set_ylabel("Mean resolution time (hours)")
    axis.set_xlabel("City")
    highest_city = means.idxmax()
    axis.set_title(
        f"Highest metro mean: {highest_city} ({means.loc[highest_city]:.1f} hours)"
    )
    axis.tick_params(axis="x", rotation=15)
    for bar, value in zip(bars, means.values):
        axis.annotate(
            f"{value:.1f}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center",
            va="bottom",
        )
    figure.tight_layout()
    return figure


def chart_resolution_hist(tickets):
    """Plot the distribution of closed-ticket resolution hours."""
    closed = _closed_resolution(tickets)
    values = closed["resolution_hours"]
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.hist(values, bins=20, color="#2c7bb6", edgecolor="white")
    axis.set_xlabel("Resolution time (hours)")
    axis.set_ylabel("Closed tickets")
    axis.set_title(
        f"Closed-ticket resolution: n={len(values):,}, median={values.median():.1f} hours"
    )
    figure.tight_layout()
    return figure


def chart_corr_heatmap(features):
    """Plot the correlation matrix of numeric subscriber feature columns."""
    numeric_features = features.apply(pd.to_numeric, errors="coerce").dropna(
        axis=1, how="all"
    )
    correlations = numeric_features.corr()
    figure, axis = plt.subplots(figsize=(10, 8))
    image = axis.imshow(correlations.to_numpy(), vmin=-1, vmax=1, cmap="coolwarm")
    axis.set_xticks(range(len(correlations.columns)))
    axis.set_yticks(range(len(correlations.index)))
    axis.set_xticklabels(correlations.columns, rotation=60, ha="right")
    axis.set_yticklabels(correlations.index)
    figure.colorbar(image, ax=axis, label="Pearson correlation")

    if len(correlations.columns) > 1:
        upper = correlations.where(
            np.triu(np.ones(correlations.shape, dtype=bool), k=1)
        ).stack()
        if not upper.empty:
            pair = upper.abs().idxmax()
            strongest = upper.loc[pair]
            finding = f"{pair[0]} / {pair[1]}: r={strongest:.2f}"
        else:
            finding = "no feature pairs"
    else:
        finding = "one numeric feature"
    axis.set_title(f"Subscriber feature correlation matrix: {finding}")
    figure.tight_layout()
    return figure
