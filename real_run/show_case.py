"""Build a shareable example for any archived post-2023 REVERT test case."""

import argparse
import json
import os
from pathlib import Path

from validate_paths import RESULTS
from walk_forward import RUN_DIR, fold_features

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


FORECASTS = RESULTS / "downside_calibration" / "test_2024_onward"
OUTPUT = RUN_DIR / "example_report"
EVENT_WEIGHT = 5.0
TARGET = 0.30


def select_forecast(date, code):
    with np.load(FORECASTS / "test_paths.npz") as archive:
        keys = pd.DataFrame({"date": archive["date"], "code": archive["code"]})
        if date is None and code is None:
            date, code = keys.sort_values(["date", "code"]).iloc[0]
        matches = keys.index[keys.date.eq(date) & keys.code.eq(code)]
        if len(matches) != 1:
            raise ValueError(f"No archived forecast for {date} / {code}.")
        paths = archive["generated_returns"][matches[0]]
    assert paths.shape == (500, 60) and np.isfinite(paths).all()
    return date, code, paths


def predict_hit(date, code, first_test_year):
    meta, train, test, features, _, _ = fold_features(first_test_year, final_test=True)
    selected = test & meta["date"].eq(pd.Timestamp(date)).to_numpy() & meta["code"].eq(code).to_numpy()
    if selected.sum() != 1:
        raise ValueError(f"Could not align {date} / {code} with its historical features.")
    weights = np.where(meta.loc[train, "is_event"], EVENT_WEIGHT, 1.0)
    model = LogisticRegression(max_iter=2000)
    model.fit(features[train], meta.loc[train, "close_hit_30"], sample_weight=weights)
    return float(model.predict_proba(features[selected])[0, 1])


def render_forecast(summary, paths, destination):
    font = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "malgun.ttf"
    if font.exists():
        fontManager.addfont(font)
        plt.rcParams["font.family"] = FontProperties(fname=font).get_name()
    plt.rcParams["axes.unicode_minus"] = False

    lower, median, upper = np.quantile(paths, [0.10, 0.50, 0.90], axis=0)
    days = np.arange(paths.shape[1] + 1)
    fig, ax = plt.subplots(figsize=(10, 5.5), facecolor="white")
    fig.subplots_adjust(left=0.11, right=0.95, top=0.68, bottom=0.14)
    text = "#192b42"
    fig.text(0.11, 0.91, "투매 이후 60거래일 전망", fontsize=23, weight="bold", color=text)
    fig.text(0.11, 0.845, f'{summary["code"]}   |   {summary["date"]}', fontsize=12, color="#4d6075")
    fig.text(0.11, 0.76, f'+30% 도달 확률  {summary["probability_hit_30"]:.1%}',
             fontsize=13, weight="bold", color="#245fba")
    fig.text(0.53, 0.76, f'보정한 저점 예상선  {summary["calibrated_low_q10"]:.1%}',
             fontsize=13, weight="bold", color="#9e374c")
    fig.text(0.11, 0.715, "로지스틱 회귀 · 60거래일 이내", fontsize=9, color="#4d6075")
    fig.text(0.53, 0.715, f'REVERT 하위 10% 저점에서 {100 * summary["downside_adjustment"]:.2f}%p 차감',
             fontsize=9, color="#4d6075")

    ax.fill_between(days, np.r_[0, lower], np.r_[0, upper], color="#c5dcf7",
                    label="500개 경로의 중앙 80% 범위")
    ax.plot(days, np.r_[0, median], color="#245fba", linewidth=2.2, label="경로 중앙값")
    ax.axhline(TARGET, color="#9a661c", linewidth=1.5, linestyle="--", label="+30% 목표")
    ax.axhline(summary["calibrated_low_q10"], color="#9e374c", linewidth=1.8,
               linestyle="--", label="보정한 저점 예상선")
    ax.set(xlim=(0, 60), xlabel="투매 이후 거래일", ylabel="투매일 종가 대비 수익률")
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", color="#dee6ee", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", ncols=2, fontsize=9, facecolor="white", framealpha=0.95)
    fig.savefig(destination, dpi=165)
    plt.close(fig)


def write_report(summary, paths, output, *, announce=True):
    destination = output / f'{summary["date"]}_{summary["code"]}'
    destination.mkdir(parents=True, exist_ok=True)
    render_forecast(summary, paths, destination / "forecast.png")
    frame = pd.DataFrame(paths, columns=[f"day_{day:02}" for day in range(1, paths.shape[1] + 1)])
    frame.index += 1
    frame.to_csv(destination / "paths.csv", index_label="path")
    (destination / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if announce:
        print(json.dumps(summary, indent=2))
        print(f"Saved report to {destination.relative_to(RUN_DIR)}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", help="Signal date in YYYY-MM-DD format")
    parser.add_argument("--code", help="Six-digit stock code")
    args = parser.parse_args()
    if (args.date is None) != (args.code is None):
        parser.error("--date and --code must be supplied together")
    try:
        date, code, paths = select_forecast(args.date, args.code)
    except ValueError as error:
        parser.error(str(error))

    adjustment = json.loads((FORECASTS / "frozen_adjustment.json").read_text(encoding="utf-8"))
    probability = predict_hit(date, code, adjustment["first_test_year"])
    low = float(np.quantile(paths.min(axis=1), adjustment["tail_probability"]))
    margin = adjustment["worst_return_margin"]
    summary = {
        "date": date, "code": code, "horizon_trading_days": paths.shape[1], "paths": paths.shape[0],
        "probability_model": "logistic_regression", "probability_hit_30": probability,
        "path_model": "REVERT", "lambda": adjustment["lambda"], "path_source": "archived_test_forecast",
        "raw_low_q10": low, "downside_adjustment": margin, "calibrated_low_q10": max(-1.0, low - margin),
    }
    write_report(summary, paths, OUTPUT)


if __name__ == "__main__":
    main()
