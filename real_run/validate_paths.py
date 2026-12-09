"""Compare REVERT's out-of-sample price bands and downside forecasts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import subprocess
import sys

from walk_forward import OUTPUT, YEARS, fit_and_predict, fold_data, read_metadata

import numpy as np
import pandas as pd


WEIGHTS = (5, 20)
EARLY_YEARS = (2018, 2019, 2020)
INTERVAL = 0.80
TAIL = 0.10
RESULTS = OUTPUT / "path_validation"
CASES = ["date", "code"]


def path_file(year, weight):
    return RESULTS / f"paths_{year}_lambda_{weight}.npz"


def generate_fold(year, weight):
    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    meta, train, val, tensors = fold_data(year)
    print(f"{year} lambda={weight}: generating forecasts for {val.sum()} validation cases", flush=True)
    generated = fit_and_predict(year, True, train, val, tensors, meta,
                                hit_weight=weight, return_paths=True)
    assert generated.shape == (int(val.sum()), 500, 60) and np.isfinite(generated).all()
    recent = meta.loc[val]
    actual = tensors[0][val, 0, :]
    scale = recent["scale"].to_numpy()
    threshold = tensors[-1][val]
    hit_probability = (generated.max(axis=2) >= threshold[:, None]).mean(axis=1)
    returns = np.expm1(generated.astype(np.float64) * scale[:, None, None])
    actual_returns = np.expm1(actual.astype(np.float64) * scale[:, None])
    destination = path_file(year, weight)
    temporary = destination.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream, date=recent.date.dt.strftime("%Y-%m-%d").to_numpy(dtype="U10"),
            code=recent.code.to_numpy(dtype="U6"), generated_returns=returns.astype(np.float32),
            actual_returns=actual_returns, hit_probability=hit_probability,
        )
    temporary.replace(destination)


def score_cases(actual, generated):
    """Each row scores a full 60-day trajectory in simple return units."""
    alpha = 1 - INTERVAL
    lower, upper = np.quantile(generated, [alpha / 2, 1 - alpha / 2], axis=1)
    forecast_low = np.quantile(generated.min(axis=2), TAIL, axis=1)
    return score_bounds(actual, lower, upper, forecast_low)


def score_bounds(actual, lower, upper, forecast_low):
    width = upper - lower
    below = np.maximum(lower - actual, 0)
    above = np.maximum(actual - upper, 0)
    interval_score = width + (2 / (1 - INTERVAL)) * (below + above)

    true_low = actual.min(axis=1)
    low_error = true_low - forecast_low
    tail_score = np.maximum(TAIL * low_error, (TAIL - 1) * low_error)
    return {
        "coverage_80": ((below == 0) & (above == 0)).mean(axis=1),
        "mean_width_80": width.mean(axis=1),
        "interval_score_80": interval_score.mean(axis=1),
        "below_band": (below > 0).mean(axis=1),
        "above_band": (above > 0).mean(axis=1),
        "actual_worst_return": true_low,
        "predicted_worst_return_q10": forecast_low,
        "downside_breach": true_low < forecast_low,
        "downside_pinball_q10": tail_score,
    }


def read_scores(year, weight):
    with np.load(path_file(year, weight)) as saved:
        actual = saved["actual_returns"]
        generated = saved["generated_returns"]
        assert generated.shape == (len(actual), 500, 60)
        assert np.isfinite(actual).all() and np.isfinite(generated).all()
        return pd.DataFrame({
            "year": year, "lambda": weight, "date": saved["date"], "code": saved["code"],
            "p_hit_reproduced": saved["hit_probability"], **score_cases(actual, generated),
        })


def write_comparison():
    cases = pd.concat([read_scores(year, weight) for year, weight in product(YEARS, WEIGHTS)],
                      ignore_index=True)
    baseline = pd.read_csv(OUTPUT / "predictions_extended.csv", dtype={"code": str})
    for weight, original in [(5, "p_hit_loss_5"), (20, "p_hit_loss_on")]:
        subset = cases.loc[cases["lambda"].eq(weight)]
        matched = subset.merge(baseline, on=CASES, validate="one_to_one")
        assert len(matched) == len(subset) == len(baseline)
        assert matched["year_x"].eq(matched["year_y"]).all()
        max_difference = (matched.p_hit_reproduced - matched[original]).abs().max()
        print(f"lambda={weight} largest change from previous hit probability: {max_difference:.6f}")

    metrics = cases.drop(columns=["year", "lambda", *CASES, "p_hit_reproduced"]).columns.tolist()
    measures = {column: (column, "mean") for column in metrics}
    measures["events"] = ("code", "size")
    measures["downside_breach_count"] = ("downside_breach", "sum")
    by_year = cases.groupby(["year", "lambda"]).agg(**measures).reset_index()
    total = cases.groupby("lambda").agg(**measures).reset_index().assign(year="pooled")
    summary = pd.concat([by_year, total], ignore_index=True)
    cases.to_csv(RESULTS / "case_scores.csv", index=False)
    summary.to_csv(RESULTS / "comparison.csv", index=False)
    print(summary[["year", "lambda", "events", "coverage_80", "mean_width_80",
                   "interval_score_80", "downside_breach_count", "downside_pinball_q10"]]
          .round(4).to_string(index=False), flush=True)


def launch(job):
    year, weight = job
    if path_file(year, weight).exists():
        return
    subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()),
                    "--year", str(year), "--weight", str(weight)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, choices=(*EARLY_YEARS, *YEARS))
    parser.add_argument("--weight", type=int, choices=WEIGHTS)
    args = parser.parse_args()
    if (args.year is None) != (args.weight is None):
        parser.error("--year and --weight must be supplied together")
    RESULTS.mkdir(exist_ok=True)
    if args.year:
        generate_fold(args.year, args.weight)
        return
    jobs = [(year, weight) for weight in WEIGHTS for year in YEARS]
    with ThreadPoolExecutor(max_workers=len(YEARS)) as pool:
        list(pool.map(launch, jobs))
    write_comparison()


if __name__ == "__main__":
    main()
