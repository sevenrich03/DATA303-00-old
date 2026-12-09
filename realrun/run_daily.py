"""Refresh market data and forecast all eligible sell-off signals for one trading day."""

import argparse
import csv
from datetime import date, datetime
import json
from urllib.error import URLError
from uuid import uuid4
from zoneinfo import ZoneInfo

from forecast_case import case_inputs, load_forecaster, predict_case, snapshot
from market_cache import cached_pairs, latest_day, refresh_year, staging_directory
from show_case import write_report
from train_forecast_models import BUNDLE
from walk_forward import RUN_DIR

import pandas as pd
import torch


OUTPUT = RUN_DIR / "daily_forecasts"
SEOUL = ZoneInfo("Asia/Seoul")
FIELDS = [
    "code", "stock_name", "status", "probability_hit_30", "calibrated_low_q10",
    "paths", "horizon_trading_days", "report", "reason",
]


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def data_for_date(cutoff, cached_only):
    refresh = {"status": "cached_only"}
    if not cached_only:
        try:
            refresh = refresh_year(RUN_DIR, cutoff.year)
        except (URLError, TimeoutError, ValueError) as error:
            refresh = {"status": "cached_after_refresh_error", "reason": str(error)}
            print(f"Market refresh failed. Using the verified local cache: {error}", flush=True)
    pairs = cached_pairs(RUN_DIR)
    common, stock_day, index_day = latest_day(pairs, pd.Timestamp(cutoff))
    return pairs, refresh, common.date(), stock_day.date(), index_day.date()


def build_reports(signal_date, pairs, bundle, stage):
    config = bundle["data_config"]
    panels, features, events, names = snapshot(signal_date, RUN_DIR, config, pairs=pairs)
    signal = pd.Timestamp(signal_date)
    active = events.loc[signal]
    codes = sorted(active.index[active])
    forecaster = None
    records = []
    for code in codes:
        stock_name = names.get(code, "")
        try:
            inputs = case_inputs(signal, code, panels, features, events, config, bundle["scaler"])
        except ValueError as error:
            records.append({"code": code, "stock_name": stock_name, "status": "excluded", "reason": str(error)})
            continue
        if forecaster is None:
            forecaster = load_forecaster(bundle)
        summary, paths = predict_case(bundle, signal_date, code, stock_name, *inputs, forecaster=forecaster)
        write_report(summary, paths, stage, announce=False)
        records.append({
            "code": code, "stock_name": stock_name, "status": "forecast",
            "probability_hit_30": summary["probability_hit_30"],
            "calibrated_low_q10": summary["calibrated_low_q10"],
            "paths": summary["paths"], "horizon_trading_days": summary["horizon_trading_days"],
            "report": f"{signal_date}_{code}/forecast.png",
        })
    return records


def run(requested_date=None, cached_only=False):
    torch.set_num_threads(4)
    today = datetime.now(SEOUL).date()
    cutoff = requested_date or today
    if cutoff > today:
        raise ValueError("Choose a date on or before the current Seoul date.")
    pairs, refresh, common, stock_day, index_day = data_for_date(cutoff, cached_only)
    if requested_date and requested_date != common:
        raise ValueError(f"Both market sources must cover {requested_date}. Latest common date through that day: {common}.")
    signal_date = common.isoformat()
    print(f"Forecast date {signal_date} | stock data through {stock_day} | KOSPI through {index_day}", flush=True)
    bundle = torch.load(BUNDLE, map_location="cpu", weights_only=True)
    if signal_date <= bundle["training_end"]:
        raise ValueError("Choose a trading date after the saved model's training cutoff.")
    date_folder = OUTPUT / signal_date
    date_folder.mkdir(parents=True, exist_ok=True)
    run_id = f'{datetime.now(SEOUL):%Y%m%d_%H%M%S}_{uuid4().hex[:8]}'
    destination = date_folder / run_id
    with staging_directory(date_folder) as temporary:
        stage = temporary / "report"
        stage.mkdir()
        records = build_reports(signal_date, pairs, bundle, stage)
        with (stage / "signals.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(records)
        count = sum(row["status"] == "forecast" for row in records)
        status = "completed" if count else ("no_eligible_candidates" if records else "no_candidates")
        manifest = {
            "status": status, "signal_date": signal_date,
            "latest_stock_date": stock_day.isoformat(), "latest_kospi_date": index_day.isoformat(),
            "candidates": len(records), "forecasts": count, "excluded": len(records) - count,
            "training_cutoff": bundle["training_end"], "refresh": refresh,
            "result_directory": destination.relative_to(RUN_DIR).as_posix(),
        }
        write_json(stage / "run.json", manifest)
        stage.rename(destination)
        if requested_date is None:
            next_pointer = temporary / "latest.json"
            write_json(next_pointer, manifest)
            next_pointer.replace(OUTPUT / "latest.json")
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", type=date.fromisoformat, help="Replay a specific trading date (YYYY-MM-DD)")
    parser.add_argument("--cached-only", action="store_true", help="Use existing data without a network refresh")
    options = parser.parse_args()
    try:
        run(options.date, options.cached_only)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
