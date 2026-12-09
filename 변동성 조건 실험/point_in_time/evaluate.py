"""Score the frozen ABS15/VOL15 models and calculate path-based trade statistics."""

import ast
import json
import math
from pathlib import Path
import sys

from build_cohort import HERE, EXPERIMENT, OUTPUT, PROJECT, MODES, source

sys.path.insert(0, str(EXPERIMENT))
from run_experiment import (RESULTS as TRAINED, TARGET, TAIL, TIE_TOLERANCE,
                            load_notebook, metadata, paired_seed)

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import torch


OBSERVED = ("observed", "observed_with_halt")


def trade_plan_function():
    (path,) = PROJECT.glob("*/02_cvae_train.ipynb")
    code = "".join(json.loads(path.read_text(encoding="utf-8-sig"))["cells"][9]["source"])
    (function,) = [item for item in ast.parse(code).body
                  if isinstance(item, ast.FunctionDef) and item.name == "trade_plan"]
    scope = {"np": np, "TARGET": TARGET}
    exec(compile(ast.Module(body=[function], type_ignores=[]), f"{path.name}:trade_plan", "exec"), scope)
    return scope["trade_plan"]


def fit_logistic(mode):
    folder = source(mode)
    meta = metadata(folder)
    train = meta.split.eq("train").to_numpy()
    with np.load(folder / "dataset.npz") as saved:
        c = saved["C"][train, :15]
        peak = saved["Y"][train, 0].max(axis=1).astype(np.float64)
    hit = peak * meta.loc[train, "scale"].to_numpy() >= np.log1p(TARGET) - TIE_TOLERANCE
    weight = np.where(meta.loc[train, "is_event"], 5.0, 1.0)
    model = LogisticRegression(max_iter=2000)
    with threadpool_limits(limits=2):
        model.fit(c, hit, sample_weight=weight)
    return model


def simulate(scope, seq, condition, row):
    model = scope["model"]
    with torch.inference_mode(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(paired_seed(row.date, row.code))
        h = model.cond(torch.from_numpy(seq[None]), torch.from_numpy(condition[None]))
        count = scope["N_PATHS"]
        out = model.decode(torch.randn(count, scope["LATENT_DIM"]), h.expand(count, -1))
        depth = torch.full((count,), row.dd_log / row.scale, dtype=torch.float32)
        path, _ = scope["decode_paths"](out, depth)
    result = np.expm1(path.numpy().astype(np.float64) * row.scale)
    assert result.shape == (500, 60) and np.isfinite(result).all()
    return result


def first_day(mask):
    return np.where(mask.any(axis=1), mask.argmax(axis=1) + 1, np.inf)


def calibration_margin(errors):
    rank = math.ceil((len(errors) + 1) * (1 - TAIL))
    if rank > len(errors):
        raise ValueError("Too few complete 2023 cases for a 10% lower cutoff.")
    return max(0.0, float(np.partition(errors, rank - 1)[rank - 1]))


def evaluate_mode(mode, cohort, arrays, plan):
    arm = f"{mode}15"
    scope = load_notebook(arm, 15, OUTPUT)
    scope["model"].load_state_dict(torch.load(TRAINED / arm / "model.pt", map_location="cpu", weights_only=True))
    scope["model"].eval()
    logistic = fit_logistic(mode)
    past, condition, actual = arrays["past"], arrays[f"condition_{mode.lower()}"], arrays["close"]
    test_rows = cohort[cohort.past_status.eq("eligible") & cohort[f"{mode.lower()}_signal"]]
    probabilities = logistic.predict_proba(condition[test_rows.index])[:, 1]
    forecasts, records, curves = {}, [], []
    for (i, row), p_logistic in zip(test_rows.iterrows(), probabilities):
        paths = simulate(scope, past[i], condition[i], row)
        forecasts[i] = paths
        metrics = plan(paths, target=TARGET, stop_q=TAIL)
        low_q10 = float(metrics["stop_level"])
        hit_curve = metrics["hit_curve"]
        scores = {
            "row": i, "arm": arm, "date": row.date, "code": row.code, "split": row.split,
            "outcome_status": row.outcome_status, "p_logistic_60": p_logistic,
            "p_revert_60": hit_curve[-1], "median_hit_day_if_hit": metrics["hit_day_median"],
            "median_bottom_day": metrics["bottom_day_median"],
            "median_extra_drop": metrics["extra_drop_median"],
            "low_q10_raw": low_q10, "p_stop_before_target_raw": metrics["p_stop_first"],
        }
        if row.outcome_status in OBSERVED:
            close = actual[i]
            assert np.isfinite(close).all()
            lo, hi = np.quantile(paths, [TAIL, 1 - TAIL], axis=0)
            scores.update(
                actual_low=close.min(), actual_hit=int(close.max() >= TARGET - 1e-12),
                coverage_80=((close >= lo) & (close <= hi)).mean(),
            )
        records.append(scores)
        curves.extend({"arm": arm, "date": row.date, "code": row.code, "day": day,
                       "p_revert_reached_target": value} for day, value in enumerate(hit_curve, 1))

    frame = pd.DataFrame(records)
    val = frame[frame.split.eq("val") & frame.outcome_status.isin(OBSERVED)]
    margin = calibration_margin((val.low_q10_raw - val.actual_low).to_numpy())
    after_calibration = frame.split.eq("test")
    frame.loc[after_calibration, "low_q10_calibrated"] = (
        frame.loc[after_calibration, "low_q10_raw"] - margin
    ).clip(lower=-1)
    for index, row in frame.loc[after_calibration].iterrows():
        paths = forecasts[row["row"]]
        hit = first_day(paths >= TARGET)
        stop = first_day(paths <= row.low_q10_calibrated)
        frame.loc[index, "p_stop_before_target_calibrated"] = (stop < hit).mean()
    return frame, pd.DataFrame(curves), {"arm": arm, "cases_2023": len(val), "margin": margin}


def scores_by_cohort(predictions, cohort):
    names = cohort.set_index(cohort.index)[["abs_signal", "vol_signal"]]
    records = []
    for (arm, split), frame in predictions.groupby(["arm", "split"]):
        observed = frame[frame.outcome_status.isin(OBSERVED)]
        matched = observed.row.map(names.abs_signal & names.vol_signal)
        for group, rows in [("native", observed), ("shared", observed[matched])]:
            hits = rows.actual_hit
            summary = {
                "arm": arm, "split": split, "cohort": group, "scoreable_cases": len(rows),
                "hits": int(hits.sum()), "coverage_80": rows.coverage_80.mean(),
                "brier_logistic": ((rows.p_logistic_60 - hits) ** 2).mean(),
                "brier_revert": ((rows.p_revert_60 - hits) ** 2).mean(),
                "auc_logistic": roc_auc_score(hits, rows.p_logistic_60) if hits.nunique() > 1 else np.nan,
                "auc_revert": roc_auc_score(hits, rows.p_revert_60) if hits.nunique() > 1 else np.nan,
            }
            for method in ("raw", "calibrated"):
                column = f"low_q10_{method}"
                scored = rows[rows[column].notna()]
                error = scored.actual_low - scored[column]
                summary[f"downside_cases_{method}"] = len(scored)
                summary[f"below_q10_{method}"] = int((error < 0).sum()) if len(scored) else None
                summary[f"pinball_{method}"] = np.maximum(TAIL * error, (TAIL - 1) * error).mean()
            records.append(summary)
    return pd.DataFrame(records)


def counts(cohort):
    parts = []
    for mode in MODES:
        subset = cohort[cohort[f"{mode.lower()}_signal"]].assign(filter=mode)
        counts_by_mode = subset.groupby(["filter", "split", "past_status", "outcome_status"]).size()
        parts.append(counts_by_mode.rename("cases").reset_index())
    return pd.concat(parts, ignore_index=True)


def reconcile_test_cohorts(cohort):
    parts = []
    for mode in MODES:
        fields = ["date", "code"]
        prior = metadata(source(mode))
        prior = prior.loc[prior.split.eq("test") & prior.is_event, fields].assign(in_previous_test=True)
        current = cohort.loc[cohort.split.eq("test") & cohort[f"{mode.lower()}_signal"],
                             fields + ["past_status", "outcome_status"]]
        joined = prior.merge(current, on=fields, how="outer", validate="one_to_one")
        joined["in_previous_test"] = joined["in_previous_test"].eq(True)
        joined["current_status"] = joined.outcome_status.fillna("signal_not_reconstructed")
        joined.loc[joined.past_status.notna() & joined.past_status.ne("eligible"),
                   "current_status"] = joined.past_status
        joined["current_scoreable"] = joined.past_status.eq("eligible") & joined.outcome_status.isin(OBSERVED)
        parts.append(joined.assign(filter=mode))
    return pd.concat(parts, ignore_index=True)


def main():
    torch.set_num_threads(4)
    cohort = pd.read_csv(OUTPUT / "cohort_with_outcomes.csv", dtype={"code": str})
    records, curves, margins = [], [], []
    with np.load(OUTPUT / "cohort_arrays.npz") as data:
        arrays = {key: data[key] for key in ("past", "condition_abs", "condition_vol", "close")}
    plan = trade_plan_function()
    for mode in MODES:
        result, curve, margin = evaluate_mode(mode, cohort, arrays, plan)
        records.append(result)
        curves.append(curve)
        margins.append(margin)
    result = pd.concat(records, ignore_index=True)
    summary = scores_by_cohort(result, cohort)
    result.to_csv(OUTPUT / "predictions_and_trade_plan.csv", index=False)
    pd.concat(curves).to_csv(OUTPUT / "daily_hit_curves.csv", index=False)
    pd.DataFrame(margins).to_csv(OUTPUT / "calibration_2023.csv", index=False)
    counts(cohort).to_csv(OUTPUT / "cohort_counts.csv", index=False)
    reconcile_test_cohorts(cohort).to_csv(OUTPUT / "reconcile_previous_test.csv", index=False)
    summary.to_csv(OUTPUT / "comparison.csv", index=False)
    print(pd.DataFrame(margins).to_string(index=False))
    print(summary[summary.split.eq("test")].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
