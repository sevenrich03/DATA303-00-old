"""Compare candidate capitalization using market cap published on the signal date."""

from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
DEPENDENCIES = HERE / ".deps"
if DEPENDENCIES.is_dir():
    sys.path.insert(0, str(DEPENDENCIES))

import numpy as np
import pandas as pd


KEYS = ["date", "code"]
SOURCE = {
    "ABS": "data-20261206*/data/events.csv",
    "VOL": "data_vol-20261206*/data_vol/events.csv",
}


def candidates():
    rows = []
    for mode, pattern in SOURCE.items():
        (path,) = PROJECT.glob(pattern)
        table = pd.read_csv(path, usecols=[*KEYS, "split", "success"], dtype={"code": str},
                            parse_dates=["date"])
        assert not table.duplicated(KEYS).any()
        rows.append(table.assign(filter=mode))
    return pd.concat(rows, ignore_index=True)


def capitalization(table):
    rows = []
    for year, events in table.groupby(table.date.dt.year):
        path = PROJECT / "real_run" / "marcap" / f"marcap-{year}.parquet"
        market = pd.read_parquet(path, columns=["Date", "Code", "Marcap"])
        market = market.rename(columns={"Date": "date", "Code": "code", "Marcap": "market_cap"})
        market["date"] = pd.to_datetime(market.date)
        market["code"] = market.code.astype(str).str.zfill(6)
        aligned = events.merge(market, on=KEYS, how="left", validate="many_to_one")
        rows.append(aligned)
    result = pd.concat(rows, ignore_index=True)
    assert len(result) == len(table)
    return result


def main():
    joined = capitalization(candidates())
    caps = joined.market_cap
    joined["cap_band"] = np.select(
        [caps.lt(300e9), caps.ge(3e12), caps.notna()],
        ["below_300b_krw", "at_least_3t_krw", "300b_to_3t_krw"], default="missing",
    )
    all_dates = joined[joined.split.ne("purged")].assign(split="all_valid")
    by_band = pd.concat([joined, all_dates]).groupby(["filter", "split", "cap_band"]).agg(
        cases=("code", "size"), success_rate=("success", "mean"),
    ).reset_index()
    by_band["share"] = by_band.cases / by_band.groupby(["filter", "split"]).cases.transform("sum")
    output = HERE / "results"
    output.mkdir(exist_ok=True)
    joined.to_csv(output / "candidate_capitalization.csv", index=False)
    by_band.to_csv(output / "capitalization_comparison.csv", index=False)
    print(by_band[by_band.split.isin(["all_valid", "test"])].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
