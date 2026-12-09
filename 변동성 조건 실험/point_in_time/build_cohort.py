"""Detect sell-offs using causal prices and features, then attach future outcomes."""

import gc
import json
import math
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parent
PROJECT = EXPERIMENT.parent
OUTPUT = HERE / "results"
DEPENDENCIES = EXPERIMENT / ".deps"
if DEPENDENCIES.is_dir():
    sys.path.insert(0, str(DEPENDENCIES))

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd
import pyarrow.parquet as pq


ARCHIVE_END = "2026-11-26"
FIRST_SIGNAL = "2023-01-01"
LAST_VALIDATION_DATE = "2023-12-31"
MODES = ("ABS", "VOL")
KEYS = ["date", "code"]


def source(mode):
    pattern = "data-20261206*/data" if mode == "ABS" else "data_vol-20261206*/data_vol"
    (folder,) = PROJECT.glob(pattern)
    return folder


def scaler_and_config(mode):
    return json.loads((source(mode) / "config.json").read_text(encoding="utf-8-sig"))


def notebook_functions():
    (path,) = PROJECT.glob("01_data_prep_*.ipynb")
    cells = json.loads(path.read_text(encoding="utf-8-sig"))["cells"]
    scope = {"np": np, "pd": pd, "swv": sliding_window_view}
    for index in (8, 10, 12, 14):
        code = "".join(cells[index]["source"])
        if index == 12:
            global_gate = "        if np.isfinite(Cv[:, j]).sum() < W + 60:\n            continue\n"
            daily_gate = "        bad = ~np.isfinite(peak) | ~np.isfinite(Cv[t, j])"
            assert code.count(global_gate) == code.count(daily_gate) == 1
            code = code.replace(global_gate, "").replace(
                daily_gate, daily_gate + " | (np.isfinite(Cv[:, j]).cumsum()[t] < W + 60)",
            )
        exec(compile(code, f"{path.name}:cell-{index}", "exec"), scope)
    return scope


def read_prices(first, end):
    fields = ["Date", "Code", "Name", "Open", "High", "Low", "Close", "Volume", "Amount", "MarketId"]
    rename = {"Date": "date", "Code": "code", "Open": "open", "High": "high", "Low": "low",
              "Close": "close", "Volume": "volume", "Amount": "value"}
    frames, indices = [], []
    for year in range(pd.Timestamp(first).year, pd.Timestamp(end).year + 1):
        stock_path = PROJECT / "real_run" / "marcap" / f"marcap-{year}.parquet"
        names = set(pq.read_schema(stock_path).names)
        ratio = "ChagesRatio" if "ChagesRatio" in names else "ChangesRatio"
        stock = pd.read_parquet(stock_path, columns=[*fields, ratio]).rename(columns={**rename, ratio: "chg"})
        stock["date"] = pd.to_datetime(stock.date)
        stock["code"] = stock.code.astype(str).str.zfill(6)
        eligible_class = stock.MarketId.isin(["STK", "KSQ"]) & stock.code.str.fullmatch(r"\d{5}0")
        name_eligible = ~stock.Name.str.contains("스팩|리츠", na=False)
        stock = stock.loc[eligible_class & name_eligible & stock.date.between(first, end)].drop(
            columns=["Name", "MarketId"],
        )
        frames.append(stock)
        indices.append(pd.read_csv(PROJECT / "real_run" / "index" / f"{year}.csv",
                                   usecols=["Date", "Close"], parse_dates=["Date"]))
    index = pd.concat(indices).set_index("Date")["Close"].sort_index().loc[first:end]
    assert index.index.is_unique and (index > 0).all()
    return pd.concat(frames, ignore_index=True), index


def causal_adjust(cleaned):
    # Accumulate adjustments only when the recorded corporate action is observable.
    prev = cleaned.groupby("code")["close"].shift()
    ratio = cleaned.close / prev
    official = 1.0 + pd.to_numeric(cleaned.chg, errors="coerce") / 100.0
    adjust = (official / ratio).where((ratio - official).abs().gt(0.01), 1.0)
    adjust = adjust.where(adjust.gt(0) & np.isfinite(adjust), 1.0)
    factor = adjust.groupby(cleaned.code).cumprod()
    for field in ("open", "close", "high", "low"):
        cleaned[field] = cleaned[field] * factor
    cleaned["volume"] = cleaned.volume / factor
    return cleaned


def panels(cleaned, index, cfg):
    def pivot(field):
        return cleaned.pivot(index="date", columns="code", values=field).sort_index()

    quotes = pivot("close")
    if not quotes.index.equals(index.index):
        raise ValueError("Stock and KOSPI trading dates differ in the archive.")
    observed = quotes.notna()
    carried = quotes.ffill(limit=cfg["H_FUT"])
    active = carried.notna()
    open_price = pivot("open")
    high = pivot("high").fillna(carried)
    low = pivot("low").fillna(carried)
    volume = pivot("volume").fillna(0).where(active)
    value = pivot("value").fillna(0).where(active)
    halted_quote = pivot("halt").eq(True)
    halt = halted_quote | (active & ~observed)
    actual_ratio = carried / carried.shift()
    bad = (actual_ratio - 1).abs().gt(cfg["PRICE_LIMIT"] + 0.01)
    with np.errstate(divide="ignore", invalid="ignore"):
        returns = np.log(actual_ratio)
    return {"C": carried, "O": open_price, "H": high, "L": low, "V": volume,
            "VAL": value, "M": index, "R": returns, "HALT": halt, "BAD": bad,
            "LISTED": observed, "OBSERVED": observed}


def setup(first=None, end=ARCHIVE_END):
    cfg = scaler_and_config("VOL")["cfg"]
    scope = notebook_functions()
    raw, index = read_prices(first or cfg["START"], end)
    print(f"Loaded stock/index history through {end}.", flush=True)
    clean = causal_adjust(scope["clean"](raw, cfg))
    del raw
    gc.collect()
    p = panels(clean, index, cfg)
    del clean
    gc.collect()
    u = scope["build_universe"](p, cfg)
    f = scope["build_features"](p, cfg)
    signals = {mode: scope["find_events"](p, f, u, cfg, mode=mode)[0] for mode in MODES}
    return p, f, signals, cfg, scope["FEATS"][:15]


def scale_condition(features, scaler, cfg):
    names = scaler["feats"][:15]
    x = np.array(features, dtype=np.float64, copy=True)
    for name in ("rally", "vol_mult", "att_surge"):
        i = names.index(name)
        x[i] = np.log1p(max(x[i], 0))
    for name in ("sig60", "mkt_sig20"):
        i = names.index(name)
        x[i] = np.log(x[i])
    x[names.index("days_pk")] /= cfg["PEAK_WIN"]
    return np.clip((x - np.array(scaler["mu"][:15])) / np.array(scaler["sd"][:15]),
                   -5, 5).astype(np.float32)


def collect_inputs(p, f, signals, cfg, feature_names, start=FIRST_SIGNAL):
    dates = p["C"].index
    codes = p["C"].columns
    market_returns = np.log(p["M"]).diff()
    market_std = market_returns.rolling(60, min_periods=40).std()
    period, horizon = cfg["L_PAST"], cfg["H_FUT"]
    scalers = {mode: scaler_and_config(mode)["scaler"] for mode in MODES}
    keys = signals["ABS"] | signals["VOL"]
    positions = np.argwhere(keys.loc[start:].to_numpy())
    first = dates.searchsorted(start)
    records, past, abs_conditions, vol_conditions = [], [], [], []
    for i, j in positions:
        pos = i + first
        day, code = dates[pos], codes[j]
        record = {"date": day, "code": code,
                  "abs_signal": bool(signals["ABS"].iat[pos, j]), "vol_signal": bool(signals["VOL"].iat[pos, j])}
        prior = slice(pos - period + 1, pos + 1)
        raw = np.array([f[name].iat[pos, j] for name in feature_names])
        vol = raw[feature_names.index("sig60")]
        reasons = []
        if pos < period or not np.isfinite(p["C"].iloc[prior, j]).all():
            reasons.append("missing_past_price")
        if p["BAD"].iloc[prior, j].any():
            reasons.append("past_price_anomaly")
        if p["HALT"].iloc[prior, j].sum() > cfg["MAX_HALT"]:
            reasons.append("past_halt_limit")
        market_vol = market_std.iat[pos]
        if (not np.isfinite(raw).all() or not np.isfinite(market_vol)
                or min(vol, raw[feature_names.index("mkt_sig20")], market_vol) <= 0):
            reasons.append("invalid_features")
        record["past_status"] = "|".join(reasons) if reasons else "eligible"
        records.append(record)
        if reasons:
            past.append(np.full((4, period), np.nan, dtype=np.float32))
            abs_conditions.append(np.full(15, np.nan, dtype=np.float32))
            vol_conditions.append(np.full(15, np.nan, dtype=np.float32))
            continue
        turnover = p["VAL"].iloc[:, j]
        baseline = turnover.rolling(60, min_periods=40).mean().shift()
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.log((turnover.iloc[prior] + 1) / (baseline.iloc[prior] + 1)).clip(-5, 5)
            daily_range = np.log(p["H"].iloc[prior, j]) - np.log(p["L"].iloc[prior, j])
        seq = np.stack([p["R"].iloc[prior, j] / vol, daily_range / vol, ratio,
                        market_returns.iloc[prior] / market_vol])
        past.append(np.nan_to_num(seq, nan=0.0).clip(-10, 10).astype(np.float32))
        abs_conditions.append(scale_condition(raw, scalers["ABS"], cfg))
        vol_conditions.append(scale_condition(raw, scalers["VOL"], cfg))
        record["scale"] = vol * math.sqrt(horizon)
        record["dd_log"] = -math.log1p(raw[feature_names.index("dd")])
    return pd.DataFrame(records), np.stack(past), np.stack(abs_conditions), np.stack(vol_conditions)


def attach_outcomes(cohort, p, cfg):
    horizon = cfg["H_FUT"]
    n = len(cohort)
    future_close = np.full((n, horizon), np.nan)
    future_open = np.full_like(future_close, np.nan)
    tradable = np.zeros((n, horizon), dtype=bool)
    outcomes = []
    for i, row in enumerate(cohort.itertuples(index=False)):
        pos, code = p["C"].index.get_loc(row.date), row.code
        ahead = slice(pos + 1, pos + horizon + 1)
        origin = p["C"][code].iat[pos]
        close = p["C"][code].iloc[ahead].to_numpy() / origin - 1
        opening = p["O"][code].iloc[ahead].to_numpy() / origin - 1
        observed = p["OBSERVED"][code].iloc[ahead].to_numpy()
        halted = p["HALT"][code].iloc[ahead].to_numpy()
        bad = p["BAD"][code].iloc[ahead].to_numpy()
        available = len(close)
        future_close[i, :available] = close
        future_open[i, :available] = opening
        tradable[i, :available] = observed & ~halted & ~bad & np.isfinite(opening)
        terminal = len(observed) > 0 and not observed[-1] and not p["OBSERVED"][code].iloc[pos + horizon + 1:].any()
        if available < horizon:
            status = "pending_60_days"
        elif bad.any():
            status = "future_price_anomaly"
        elif terminal:
            status = "quotes_end_before_horizon"
        elif not np.isfinite(close).all():
            status = "future_prices_missing"
        elif halted.any():
            status = "observed_with_halt"
        else:
            status = "observed"
        last_date = p["C"].index[pos + available] if available else row.date
        split = ("val" if last_date <= pd.Timestamp(LAST_VALIDATION_DATE) else "crosses_2023_end"
                 ) if row.date <= pd.Timestamp(LAST_VALIDATION_DATE) else "test"
        outcomes.append({"available_future_days": available, "last_observed_market_date": last_date,
                         "future_halt_days": int(halted.sum()), "future_anomaly_days": int(bad.sum()),
                         "outcome_status": status, "split": split})
    return pd.DataFrame(outcomes), future_close, future_open, tradable


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    p, f, signals, cfg, feature_names = setup()
    cohort, past, c_abs, c_vol = collect_inputs(p, f, signals, cfg, feature_names)
    cohort.to_csv(OUTPUT / "candidates_at_signal.csv", index=False)
    outcome, close, opening, tradable = attach_outcomes(cohort, p, cfg)
    combined = pd.concat([cohort, outcome], axis=1)
    assert not combined.duplicated(KEYS).any()
    combined.to_csv(OUTPUT / "cohort_with_outcomes.csv", index=False)
    np.savez_compressed(OUTPUT / "cohort_arrays.npz", past=past, condition_abs=c_abs, condition_vol=c_vol,
                        close=close, opening=opening, tradable=tradable)
    print(combined.groupby(["split", "past_status", "outcome_status"]).size().to_string(), flush=True)


if __name__ == "__main__":
    main()
