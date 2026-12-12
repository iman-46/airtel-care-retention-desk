import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from charts import chart_city_bar, chart_corr_heatmap, chart_resolution_hist


def _has_digit(title):
    return any(character.isdigit() for character in title)


def test_city_bar_title_has_digit():
    tickets = pd.read_csv("data/clean/tickets.csv", keep_default_na=False)
    fig = chart_city_bar(tickets)
    try:
        assert _has_digit(fig.axes[0].get_title())
    finally:
        plt.close(fig)


def test_city_bar_starts_at_zero_and_has_no_legend():
    tickets = pd.read_csv("data/clean/tickets.csv", keep_default_na=False)
    fig = chart_city_bar(tickets)
    try:
        ax = fig.axes[0]
        assert ax.get_ylim()[0] == 0
        assert ax.get_legend() is None
    finally:
        plt.close(fig)


def test_resolution_hist_title_has_digit_and_more_than_five_bars():
    tickets = pd.read_csv("data/clean/tickets.csv", keep_default_na=False)
    fig = chart_resolution_hist(tickets)
    try:
        ax = fig.axes[0]
        assert _has_digit(ax.get_title())
        assert len(ax.patches) > 5
    finally:
        plt.close(fig)


def test_corr_heatmap_title_has_digit():
    features = pd.read_csv("outputs/subscriber_features.csv", keep_default_na=False)
    fig = chart_corr_heatmap(features)
    try:
        assert _has_digit(fig.axes[0].get_title())
    finally:
        plt.close(fig)
