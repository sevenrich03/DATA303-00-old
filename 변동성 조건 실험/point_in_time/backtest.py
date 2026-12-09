"""Compare per-signal hold vs close-triggered target/stop rules with trading costs."""

import json

from build_cohort import OUTPUT

import numpy as np
import pandas as pd


TARGET = 0.30
SIDE_COST = 0.0025
HORIZON = 60
OBSERVED = ("observed", "observed_with_halt")


def trade_result(entry, exit_price, intervening):
    series = np.r_[entry, intervening, exit_price]
    assert np.isfinite(series).all() and (series > 0).all()
    drawdown = (series / np.maximum.accumulate(series) - 1).min()
    gross = exit_price / entry - 1
    net = exit_price * (1 - SIDE_COST) / (entry * (1 + SIDE_COST)) - 1
    return {"gross_return": gross, "net_return": net, "trade_max_drawdown": drawdown}


def strategy(close, opening, tradable, lower=None):
    if not tradable[0]:
        return {"trade_status": "entry_not_executable"}
    entry = 1 + opening[0]
    if lower is not None:
        if not np.isfinite(lower) or lower >= TARGET:
            raise ValueError("Invalid strategy exit thresholds.")
        trigger = None
        for i in range(HORIZON):
            if not tradable[i]:
                continue
            if trigger is not None:
                exit_price = 1 + opening[i]
                return {"trade_status": "closed", "exit_reason": trigger, "exit_day": i + 1,
                        **trade_result(entry, exit_price, 1 + close[:i])}
            if close[i] >= TARGET:
                trigger = "target"
            elif close[i] <= lower:
                trigger = "stop"
    if not tradable[-1]:
        return {"trade_status": "horizon_exit_not_executable"}
    return {"trade_status": "closed", "exit_reason": "scheduled_day_60", "exit_day": HORIZON,
            **trade_result(entry, 1 + close[-1], 1 + close[:-1])}


def calculate(predictions, arrays):
    rows = []
    test = predictions[predictions.split.eq("test")]
    for row in test.itertuples(index=False):
        info = {"arm": row.arm, "row": row.row, "date": row.date, "code": row.code,
                "outcome_status": row.outcome_status}
        for name, threshold in (("hold_60", None), ("target_stop", row.low_q10_calibrated)):
            if row.outcome_status in OBSERVED:
                result = strategy(arrays["close"][row.row], arrays["opening"][row.row],
                                  arrays["tradable"][row.row], threshold)
            else:
                result = {"trade_status": row.outcome_status}
            rows.append(dict(info, strategy=name, **result))
    return pd.DataFrame(rows)


def summarize(trades, cohort):
    groups = {"native": trades, "shared": trades[trades.row.map(cohort.abs_signal & cohort.vol_signal)]}
    rows = []
    for cohort_name, selected in groups.items():
        for arm, arm_trades in selected.groupby("arm"):
            sample = arm_trades.pivot(index="row", columns="strategy", values="trade_status")
            matched = sample.index[sample.eq("closed").all(axis=1)]
            for policy, all_rows in arm_trades.groupby("strategy"):
                result = all_rows[all_rows.row.isin(matched)]
                rows.append({
                    "arm": arm, "cohort": cohort_name, "strategy": policy, "signals": len(all_rows),
                    "closed_unpaired": int(all_rows.trade_status.eq("closed").sum()),
                    "matched_closed_trades": len(result), "mean_net_return": result.net_return.mean(),
                    "median_net_return": result.net_return.median(), "win_rate": result.net_return.gt(0).mean(),
                    "worst_trade_max_drawdown": result.trade_max_drawdown.min(),
                    "mean_trade_max_drawdown": result.trade_max_drawdown.mean(),
                })
    return pd.DataFrame(rows)


def main():
    cohort = pd.read_csv(OUTPUT / "cohort_with_outcomes.csv", dtype={"code": str})
    predictions = pd.read_csv(OUTPUT / "predictions_and_trade_plan.csv", dtype={"code": str})
    with np.load(OUTPUT / "cohort_arrays.npz") as data:
        arrays = {key: data[key] for key in ("close", "opening", "tradable")}
    trades = calculate(predictions, arrays)
    summary = summarize(trades, cohort)
    rules = {
        "entry": "next market session open, skip if not executable",
        "target_stop": "thresholds relative to signal close; trigger on executable close; exit next executable open",
        "end": "scheduled day 60 close if executable",
        "cost_per_side": SIDE_COST, "target_return_vs_signal_close": TARGET,
        "cohort": "2024 onward, sufficient observed outcome, compare strategies on same closed signals",
        "drawdown_unit": "per trade; open entry, intervening closes, exit price",
        "aggregation": "per-signal arithmetic returns; signals may overlap",
    }
    (OUTPUT / "backtest_rules.json").write_text(json.dumps(rules, indent=2) + "\n", encoding="utf-8")
    trades.to_csv(OUTPUT / "trades.csv", index=False)
    summary.to_csv(OUTPUT / "backtest_comparison.csv", index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
