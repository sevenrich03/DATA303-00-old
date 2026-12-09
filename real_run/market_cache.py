"""Refresh public annual market files while retaining the original experiment inputs."""

from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
import re
import shutil
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

import pandas as pd


STOCK_REPO = "FinanceData/marcap"
INDEX_REPO = "FinanceData/fdr_krx_data_cache"
GITHUB = "https://api.github.com/repos"
RAW = "https://raw.githubusercontent.com"


@dataclass(frozen=True)
class MarketPair:
    stock: Path
    index: Path


@contextmanager
def staging_directory(parent):
    parent = parent.resolve()
    # A normal directory inherits the workspace ACL, including after files are renamed.
    stage = parent / f".staging-{uuid4().hex}"
    stage.mkdir()
    try:
        yield stage
    finally:
        if stage.resolve().parent != parent:
            raise ValueError("Staging directory no longer belongs to its output folder.")
        shutil.rmtree(stage)


def cached_pairs(root):
    pairs = {}
    for index in sorted((root / "index").glob("[0-9][0-9][0-9][0-9].csv")):
        year = int(index.stem)
        stock = next(iter(sorted((root / "marcap").glob(f"**/marcap-{year}.*"))), None)
        if stock:
            pairs[year] = MarketPair(stock, index)
    for pointer in (root / "market_cache").glob("[0-9][0-9][0-9][0-9]/active.json"):
        active = json.loads(pointer.read_text(encoding="utf-8"))
        folder = pointer.parent / active["version"]
        year = int(pointer.parent.name)
        pair = MarketPair(folder / f"marcap-{year}.parquet", folder / f"{year}.csv")
        if not pair.stock.is_file() or not pair.index.is_file():
            raise ValueError(f"Active market cache for {year} is incomplete.")
        pairs[year] = pair
    return pairs


def market_dates(pair):
    if pair.stock.suffix == ".parquet":
        stock = pd.read_parquet(pair.stock, columns=["Date"])["Date"]
    else:
        stock = pd.read_csv(pair.stock, usecols=["Date"])["Date"]
    index = pd.read_csv(pair.index, usecols=["Date", "Close"], parse_dates=["Date"])
    if index["Date"].duplicated().any() or not (index["Close"] > 0).all():
        raise ValueError("KOSPI index dates or closing prices are invalid.")
    stock_days = pd.DatetimeIndex(pd.to_datetime(stock).unique()).sort_values()
    index_days = pd.DatetimeIndex(index["Date"]).sort_values()
    if not len(stock_days) or not len(index_days) or stock_days.hasnans or index_days.hasnans:
        raise ValueError("One of the market sources has invalid or empty trading dates.")
    return stock_days, index_days


def request(url, timeout):
    return urlopen(Request(url, headers={"User-Agent": "vae-steps-market-refresh"}), timeout=timeout)


def master_commit(repo):
    with request(f"{GITHUB}/{repo}/commits/master", 30) as response:
        commit = json.load(response)["sha"]
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError(f"Invalid upstream revision for {repo}.")
    return commit


def fetch_file(repo, commit, remote_path, destination):
    with request(f"{RAW}/{repo}/{commit}/{remote_path}", 90) as response, destination.open("wb") as out:
        shutil.copyfileobj(response, out)


def refresh_year(root, year):
    commits = {"marcap": master_commit(STOCK_REPO), "kospi": master_commit(INDEX_REPO)}
    version = f'{commits["marcap"]}_{commits["kospi"]}'
    cache = root / "market_cache" / str(year)
    cache.mkdir(parents=True, exist_ok=True)
    pointer = cache / "active.json"
    previous = json.loads(pointer.read_text(encoding="utf-8")) if pointer.exists() else None
    original = json.loads((root / "sources.json").read_text(encoding="utf-8-sig"))
    local = cached_pairs(root).get(year)
    local_commits = previous["commits"] if previous else original
    if local is not None and all(local_commits.get(k) == v for k, v in commits.items()):
        return {"status": "unchanged", "commits": commits}
    destination = cache / version
    with staging_directory(cache) as staged:
        pair = MarketPair(staged / f"marcap-{year}.parquet", staged / f"{year}.csv")
        try:
            if local and local_commits.get("marcap") == commits["marcap"] and local.stock.suffix == ".parquet":
                shutil.copyfile(local.stock, pair.stock)
            else:
                fetch_file(STOCK_REPO, commits["marcap"], f"data/marcap-{year}.parquet", pair.stock)
            if local and local_commits.get("kospi") == commits["kospi"]:
                shutil.copyfile(local.index, pair.index)
            else:
                fetch_file(INDEX_REPO, commits["kospi"], f"data/index/year_ks11/{year}.csv", pair.index)
        except HTTPError as error:
            if error.code == 404 and local is None:
                return {"status": "year_not_published", "commits": commits}
            raise
        stock, index = market_dates(pair)
        both = stock.intersection(index)
        if not len(both) or set(stock.year) != {year} or set(index.year) != {year}:
            raise ValueError(f"Upstream data do not cover the requested year {year}.")
        if local:
            local_stock, local_index = market_dates(local)
            if len(local_stock.difference(stock)) or len(local_index.difference(index)):
                raise ValueError("Upstream files lost previously cached trading dates.")
        destination.mkdir(exist_ok=True)
        pair.stock.replace(destination / pair.stock.name)
        pair.index.replace(destination / pair.index.name)
        manifest = {"version": version, "commits": commits}
        temp_pointer = staged / "active.json"
        temp_pointer.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        temp_pointer.replace(pointer)
    return {"status": "updated", "commits": commits}


def latest_day(pairs, cutoff):
    stock_latest, index_latest, common_latest = None, None, None
    for year in sorted(pairs, reverse=True):
        if year > cutoff.year:
            continue
        stock, index = market_dates(pairs[year])
        stock = stock[stock <= cutoff]
        index = index[index <= cutoff]
        common = stock.intersection(index)
        if stock_latest is None and len(stock):
            stock_latest = stock[-1]
        if index_latest is None and len(index):
            index_latest = index[-1]
        if common_latest is None and len(common):
            common_latest = common[-1]
        if all(value is not None for value in (stock_latest, index_latest, common_latest)):
            return common_latest, stock_latest, index_latest
    raise ValueError("No trading date is available in both price sources.")
