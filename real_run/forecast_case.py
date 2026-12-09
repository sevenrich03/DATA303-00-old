"""Generate a new forecast from stock and index data available on the signal date."""

import argparse
from datetime import date as parse_date
import os
from pathlib import Path

INVOCATION_DIR = Path.cwd()

from market_cache import cached_pairs
from run_notebooks import RUN_DIR, run_cells
from show_case import write_report
from train_forecast_models import BUNDLE
from walk_forward import SEED, load_revert

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd
from scipy.special import expit
import torch


OUTPUT = RUN_DIR / "new_forecast"


def snapshot(signal_date, data_dir, config, *, pairs=None):
    cfg = dict(config, END=signal_date)
    years = range(pd.Timestamp(cfg["START"]).year, pd.Timestamp(signal_date).year + 1)
    if pairs is None:
        pairs = cached_pairs(data_dir)
    missing = [year for year in years if year not in pairs]
    if missing:
        raise FileNotFoundError(f"Missing stock or index data for {missing}.")
    index = pd.concat([
        pd.read_csv(pairs[year].index, usecols=["Date", "Close"], parse_dates=["Date"])
        for year in years
    ]).set_index("Date").sort_index()["Close"].loc[cfg["START"]:signal_date]
    if not index.index.is_unique or not (index > 0).all():
        raise ValueError("KOSPI index dates and prices are invalid.")

    scope = {
        "np": np, "pd": pd, "os": os, "swv": sliding_window_view,
        "stock_files": {year: str(pairs[year].stock) for year in years},
        "COLS": ["date", "code", "open", "high", "low", "close", "volume", "value"],
    }
    run_cells(
        "01*.ipynb", [4, 8, 10, 12, 14],
        {4: [
            (r"^        hits = sorted\(glob\.glob\(.+\)\)$", "        hits = [stock_files[y]]"),
            (r"^        frames\.append\(d\); used\.append\(os\.path\.basename\(path\)\)$",
              """        if cfg["END"]:
            d = d.loc[pd.to_datetime(d["Date"]) <= pd.Timestamp(cfg["END"])]
        frames.append(d); used.append(os.path.basename(path))"""),
        ]},
        scope,
    )
    raw, names = scope["fetch_marcap"](cfg)
    signal = pd.Timestamp(signal_date)
    stock_dates = pd.DatetimeIndex(raw.date.unique())
    if signal not in stock_dates:
        raise ValueError(f"No stock prices for {signal_date}. Use a trading date covered by the cache.")
    if (stock_dates > signal).any():
        raise ValueError("Stock data extend past the forecast date.")
    if len(stock_dates.difference(index.index)):
        raise ValueError("KOSPI index is missing on at least one stock trading date.")
    cleaned = scope["clean"](scope["back_adjust"](raw), cfg)
    del raw
    panels = scope["to_panels"](cleaned, index, cfg)
    del cleaned
    universe = scope["build_universe"](panels, cfg)
    features = scope["build_features"](panels, cfg)
    events, _ = scope["find_events"](panels, features, universe, cfg)
    return panels, features, events, names


def case_inputs(signal, code, panels, features, events, config, scaler):
    dates = panels["C"].index
    if signal not in dates or code not in panels["C"]:
        raise ValueError(f"No eligible price history for {code} on {signal.date()}.")
    if not events.at[signal, code]:
        raise ValueError(f"{code} did not meet this project's sell-off criteria on {signal.date()}.")
    length = config["L_PAST"]
    end = dates.get_loc(signal) + 1
    if end <= length:
        raise ValueError("The stock has insufficient historical trading days.")
    window = slice(end - length, end)
    close = panels["C"][code].iloc[window]
    if (not np.isfinite(close).all() or panels["BAD"][code].iloc[window].any()
            or panels["HALT"][code].iloc[window].sum() > config["MAX_HALT"]):
        raise ValueError("The stock's past window fails the price and halt quality checks.")

    names = scaler["feats"]
    columns = {name: i for i, name in enumerate(names)}
    raw = np.array([features[name].at[signal, code] for name in names])
    if not np.isfinite(raw).all() or min(raw[columns["sig60"]], raw[columns["mkt_sig20"]]) <= 0:
        raise ValueError("The stock or market history has invalid features.")
    stock_vol = raw[columns["sig60"]]
    scale = stock_vol * np.sqrt(config["H_FUT"])
    depth = -np.log1p(raw[columns["dd"]])
    market_log = np.log(panels["M"])
    market_returns = market_log.diff()
    market_vol = market_returns.rolling(60, min_periods=40).std().at[signal]
    if not np.isfinite(market_vol) or market_vol <= 0:
        raise ValueError("There is insufficient index variation in the past window.")
    transaction_value = panels["VAL"][code]
    average_value = transaction_value.rolling(60, min_periods=40).mean().shift(1)
    value_ratio = np.log((transaction_value + 1) / (average_value + 1)).clip(-5, 5)
    daily_range = np.log(panels["H"][code]) - np.log(panels["L"][code])
    sequence = np.stack([
        panels["R"][code].iloc[window] / stock_vol, daily_range.iloc[window] / stock_vol,
        value_ratio.iloc[window], market_returns.iloc[window] / market_vol,
    ])
    sequence = np.nan_to_num(sequence, nan=0.0).clip(-10, 10).astype(np.float32)
    for name in ("rally", "vol_mult", "att_surge"):
        i = columns[name]
        raw[i] = np.log1p(max(0.0, raw[i]))
    for name in ("sig60", "mkt_sig20"):
        i = columns[name]
        raw[i] = np.log(raw[i])
    raw[columns["days_pk"]] /= config["PEAK_WIN"]
    condition = np.clip((raw - scaler["mu"]) / scaler["sd"], -5, 5).astype(np.float32)
    return sequence, condition, float(scale), np.float32(depth) / np.float32(scale)


def load_forecaster(bundle):
    architecture = bundle["architecture"]
    horizon = architecture["H"]
    scope = load_revert((1, horizon), architecture["SEQ_CH"], architecture["VEC_DIM"])
    if any(scope[key] != value for key, value in architecture.items()):
        raise ValueError("The notebook settings differ from the saved model architecture.")
    model = scope["model"]
    model.load_state_dict(bundle["model"], strict=True)
    model.eval()
    return scope


def forecast_paths(bundle, sequence, condition, scale, depth, seed, *, forecaster=None):
    architecture = bundle["architecture"]
    horizon = architecture["H"]
    scope = forecaster if forecaster is not None else load_forecaster(bundle)
    model = scope["model"]
    count = architecture["N_PATHS"]
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        h = model.cond(torch.from_numpy(sequence[None]), torch.from_numpy(condition[None]))
        z = torch.randn(count, architecture["LATENT_DIM"])
        decoded = model.decode(z, h.expand(count, -1))
        paths, _ = scope["decode_paths"](decoded, torch.full((count,), float(depth)))
    returns = np.expm1(paths.numpy().astype(np.float64) * scale).astype(np.float32)
    if returns.shape != (count, horizon) or not np.isfinite(returns).all():
        raise ValueError("The model generated invalid forecast paths.")
    return returns


def evaluate_case(signal_date, code, data_dir):
    bundle = torch.load(BUNDLE, map_location="cpu", weights_only=True)
    if signal_date <= bundle["training_end"]:
        raise ValueError("Choose a signal date after the saved models' training cutoff.")
    cfg = bundle["data_config"]
    panel, features, events, names = snapshot(signal_date, data_dir, cfg)
    sequence, condition, scale, depth = case_inputs(pd.Timestamp(signal_date), code, panel, features,
                                                    events, cfg, bundle["scaler"])
    del panel, features, events
    return predict_case(bundle, signal_date, code, names.get(code, ""), sequence, condition, scale, depth)


def predict_case(bundle, signal_date, code, stock_name, sequence, condition, scale, depth,
                 *, forecaster=None):
    seed = SEED + 2
    paths = forecast_paths(bundle, sequence, condition, scale, depth, seed, forecaster=forecaster)
    logistic = bundle["logistic"]
    probability = float(expit(np.dot(condition, logistic["coef"]) + logistic["intercept"]))
    adjustment = bundle["adjustment"]
    low = float(np.quantile(paths.min(axis=1), adjustment["tail_probability"]))
    margin = adjustment["worst_return_margin"]
    summary = {
        "date": signal_date, "code": code, "stock_name": stock_name or "",
        "training_cutoff": bundle["training_end"],
        "latest_input_date": signal_date, "seed": seed,
        "horizon_trading_days": paths.shape[1], "paths": paths.shape[0],
        "probability_model": "logistic_regression", "probability_hit_30": probability,
        "path_model": "REVERT", "lambda": adjustment["lambda"], "path_source": "generated_on_request",
        "raw_low_q10": low, "downside_adjustment": margin, "calibrated_low_q10": max(-1.0, low - margin),
    }
    return summary, paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", required=True, help="Sell-off trading date in YYYY-MM-DD format")
    parser.add_argument("--code", required=True, help="Six-digit stock code")
    parser.add_argument("--data-dir", type=Path, default=RUN_DIR, help="Directory with marcap and index subdirectories")
    args = parser.parse_args()
    try:
        signal_date = parse_date.fromisoformat(args.date).isoformat()
        if len(args.code) != 6 or not args.code.isascii() or not args.code.isdigit():
            raise ValueError("Provide a six-digit stock code, including any leading zeros.")
        torch.set_num_threads(4)
        data_dir = (INVOCATION_DIR / args.data_dir).resolve()
        summary, paths = evaluate_case(signal_date, args.code, data_dir)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    write_report(summary, paths, OUTPUT)


if __name__ == "__main__":
    main()
