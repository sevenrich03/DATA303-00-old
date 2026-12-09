"""Compare REVERT's hit loss on expanding, year-by-year validation windows."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from run_notebooks import RUN_DIR, prepare, run_cells

import numpy as np
import pandas as pd


YEARS = (2021, 2022, 2023)
OUTPUT = RUN_DIR / "walk_forward"
SEED = 0


def read_metadata():
    return pd.read_csv("data/meta.csv", dtype={"code": str}, parse_dates=["date", "date_end"])


def save_raw_features():
    raw, rebuilt = prepare(raw_features_only=True)
    keys = ["date", "date_end", "code", "is_event", "close_hit_30"]
    pd.testing.assert_frame_equal(rebuilt[keys], read_metadata()[keys])
    np.save(OUTPUT / "raw_features.npy", raw)
    print(f"Saved raw features with {len(raw):,} aligned rows.", flush=True)


def fold_features(year, *, final_test=False):
    meta = read_metadata()
    raw = np.load(OUTPUT / "raw_features.npy")
    with Path("data/config.json").open(encoding="utf-8") as config:
        cfg = json.load(config)["cfg"]
    train_end = f"{year - 1}-12-31"
    val_end = train_end if final_test else f"{year}-12-31"
    cfg.update(TRAIN_END=train_end, VAL_END=val_end)
    available = (meta["date_end"] <= val_end).to_numpy()
    if final_test:
        available |= (meta["date"] > train_end).to_numpy()
    meta = meta.loc[available].reset_index(drop=True)
    prep = {"np": np, "pd": pd}
    run_cells("01*.ipynb", [12, 16], {}, prep)
    features, meta, scaler = prep["split_and_scale"](raw[available], meta, cfg)
    train = meta["split"].eq("train").to_numpy()
    eval_split = "test" if final_test else "val"
    val_events = (meta["split"].eq(eval_split) & meta["is_event"]).to_numpy()
    assert train.any() and val_events.any() and not (train & val_events).any()
    assert (meta.loc[train, "date_end"] <= cfg["TRAIN_END"]).all()
    assert (meta.loc[val_events, "date"] > cfg["TRAIN_END"]).all()
    if not final_test:
        assert (meta.loc[val_events, "date_end"] <= cfg["VAL_END"]).all()
    return meta, train, val_events, features, available, scaler


def fold_data(year, *, final_test=False):
    meta, train, val_events, features, available, _ = fold_features(year, final_test=final_test)
    scale = meta["scale"].to_numpy(dtype=np.float32)
    with np.load("data/dataset.npz") as data:
        data_seq = data["X"][available]
        future_close = data["Y"][available, :1, :]
    drawdown = meta["dd_log"].to_numpy(dtype=np.float32) / scale
    threshold = (np.log1p(0.30) / scale).astype(np.float32)
    return meta, train, val_events, (future_close, data_seq, features, drawdown, threshold)


def load_revert(x_shape, seq_channels, feature_count, hit_loss=True):
    import math

    import torch
    from torch import nn
    from torch.nn import functional as F
    scope = {
        "Path": Path, "np": np, "torch": torch, "nn": nn, "F": F, "math": math,
        "set_seed": torch.manual_seed, "device": torch.device("cpu"),
        "X_SHAPE": x_shape, "SEQ_CH": seq_channels,
        "VEC_DIM": feature_count, "H": x_shape[-1],
    }
    run_cells(
        "02*.ipynb", [2, 5],
        {2: [
            (r"^DATA_DIR = .*", 'DATA_DIR = "data"'),
            (r"^OUT_DIR = .*", 'OUT_DIR = "walk_forward"'),
            (r"^DECODER = .*", 'DECODER = "REVERT"'),
            (r"^HIT_LOSS = .*", f"HIT_LOSS = {hit_loss}"),
        ]},
        scope,
    )
    return scope


def train_revert(year, hit_loss, train, tensors, meta, *, hit_weight=None):
    import math

    import torch
    from torch.utils.data import DataLoader, TensorDataset

    future_close, seq, features, drawdown, threshold = tensors
    targets = meta["close_hit_30"].to_numpy(dtype=np.float32)
    scope = load_revert(future_close.shape[1:], seq.shape[1], features.shape[1], hit_loss)
    model = scope["model"]
    hit_weight = scope["LAMBDA_HIT"] if hit_weight is None else hit_weight
    weight = np.where(meta["is_event"], scope["EVENT_WEIGHT"], 1.0).astype(np.float32)
    dataset = TensorDataset(*(torch.from_numpy(values[train]) for values in (
        future_close, seq, features, weight, drawdown, threshold, targets,
    )))
    loader = DataLoader(
        dataset, batch_size=scope["BATCH_SIZE"], shuffle=True, drop_last=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=scope["LR"])
    epochs = scope["EPOCHS"]
    warmup_steps = scope["BETA_WARMUP"] * epochs * len(loader)
    hit_generator = torch.Generator().manual_seed(SEED + 1)
    started = time.perf_counter()
    step = 0
    model.train()
    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        for actual, past, condition, weights, depth, limit, target in loader:
            beta = min(1.0, step / warmup_steps)
            step += 1
            out, mu, logvar, h = model(actual, past, condition)
            reconstruction = scope["recon_nll"](actual, out, depth)
            kl = scope["kl_term"](mu, logvar)
            normalized_weights = weights / weights.sum()
            loss = (normalized_weights * (reconstruction + beta * kl)).sum()
            if hit_loss:
                # Preserve the same reconstruction noise stream in both fits.
                with torch.random.fork_rng(devices=[]):
                    torch.set_rng_state(hit_generator.get_state())
                    probability = scope["soft_hit_prob"](h, depth, limit)
                    hit_generator.set_state(torch.get_rng_state())
                hit_error = (normalized_weights * (probability - target).square()).sum()
                loss = loss + hit_weight * beta * hit_error
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        if not math.isfinite(epoch_loss):
            raise RuntimeError(f"Non-finite training loss in {year} at epoch {epoch}")
        print(
            f"{year} lambda={hit_weight if hit_loss else 0:g} epoch {epoch}/{epochs}: "
            f"{epoch_loss / len(loader):.3f} ({time.perf_counter() - started:.0f}s)",
            flush=True,
        )

    model.eval()
    return scope


def fit_and_predict(year, hit_loss, train, val, tensors, meta, *, hit_weight=None, return_paths=False):
    import torch

    scope = train_revert(year, hit_loss, train, tensors, meta, hit_weight=hit_weight)
    model = scope["model"]
    _, seq, features, drawdown, threshold = tensors
    # Score only the final epoch to avoid selecting checkpoints on these cases.
    torch.manual_seed(SEED + 2)
    count = scope["N_PATHS"]
    with torch.no_grad():
        h = model.cond(torch.from_numpy(seq[val]), torch.from_numpy(features[val]))
        z = torch.randn(len(h) * count, scope["LATENT_DIM"])
        out = model.decode(z, h.repeat_interleave(count, dim=0))
        paths, _ = scope["decode_paths"](out, torch.from_numpy(drawdown[val]).repeat_interleave(count))
        if return_paths:
            return paths.view(len(h), count, -1).numpy()
        maximum = paths.amax(dim=1).view(len(h), count)
        assert torch.isfinite(maximum).all()
        hits = maximum >= torch.from_numpy(threshold[val])[:, None]
        return hits.sum(dim=1).numpy() / count


def run_fold(year, destination, compare_weight_five=False):
    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    meta, train, val, tensors = fold_data(year)
    print(f"{year}: {train.sum():,} train samples; {val.sum()} validation events.", flush=True)
    predictions = meta.loc[val, ["date", "code", "close_hit_30"]].copy()
    predictions.insert(0, "year", year)
    if compare_weight_five:
        from sklearn.linear_model import LogisticRegression

        features = tensors[2]
        targets = meta["close_hit_30"].to_numpy(dtype=int)
        weights = np.where(meta["is_event"], 5.0, 1.0)
        logistic = LogisticRegression(max_iter=2000)
        logistic.fit(features[train], targets[train], sample_weight=weights[train])
        probabilities = logistic.predict_proba(features[val])[:, 1]
        predictions["p_logistic"] = probabilities
        brier = np.mean((probabilities - targets[val]) ** 2)
        print(f"{year} logistic regression validation Brier: {brier:.6f}", flush=True)
        predictions["p_hit_loss_5"] = fit_and_predict(
            year, True, train, val, tensors, meta, hit_weight=5.0,
        )
    else:
        predictions["p_hit_loss_off"] = fit_and_predict(year, False, train, val, tensors, meta)
        predictions["p_hit_loss_on"] = fit_and_predict(year, True, train, val, tensors, meta)
    predictions.to_csv(destination, index=False)


def summarize(predictions):
    def metrics(group):
        actual = group["close_hit_30"].astype(int)
        off = ((group["p_hit_loss_off"] - actual) ** 2).mean()
        on = ((group["p_hit_loss_on"] - actual) ** 2).mean()
        return {
            "events": len(group), "hits": actual.sum(), "actual_rate": actual.mean(),
            "mean_probability_off": group["p_hit_loss_off"].mean(),
            "mean_probability_on": group["p_hit_loss_on"].mean(),
            "brier_off": off, "brier_on": on, "brier_on_minus_off": on - off,
        }

    summary = {year: metrics(rows) for year, rows in predictions.groupby("year")}
    summary["pooled"] = metrics(predictions)
    return pd.DataFrame.from_dict(summary, orient="index").rename_axis("validation_year")


def extend_comparison(baseline, additional):
    keys = ["year", "date", "code", "close_hit_30"]
    align = lambda df: df[keys].sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(align(baseline), align(additional))
    predictions = baseline.merge(additional, on=keys, validate="one_to_one")
    models = {
        "lambda_0": "p_hit_loss_off",
        "lambda_5": "p_hit_loss_5",
        "lambda_20": "p_hit_loss_on",
        "logistic": "p_logistic",
    }
    assert predictions[list(models.values())].apply(lambda p: p.between(0, 1)).all().all()

    def metrics(group):
        actual = group["close_hit_30"].astype(int)
        row = {"events": len(group), "hits": actual.sum(), "actual_rate": actual.mean()}
        for model, column in models.items():
            row[f"brier_{model}"] = ((group[column] - actual) ** 2).mean()
            row[f"mean_probability_{model}"] = group[column].mean()
        return row

    summary = {year: metrics(rows) for year, rows in predictions.groupby("year")}
    summary["pooled"] = metrics(predictions)
    comparison = pd.DataFrame.from_dict(summary, orient="index").rename_axis("validation_year")
    return predictions, comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--year", type=int, choices=YEARS)
    parser.add_argument("--fold-output", type=Path)
    parser.add_argument("--compare-weight-five", action="store_true")
    options = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    if options.year:
        run_fold(options.year, options.fold_output, options.compare_weight_five)
        return
    if options.prepare:
        save_raw_features()
    if options.compare_weight_five:
        baseline = pd.read_csv(OUTPUT / "predictions.csv", dtype={"code": str})
    with TemporaryDirectory(dir=OUTPUT) as folder:
        def launch(year):
            path = Path(folder) / f"{year}.csv"
            command = [sys.executable, "-u", __file__, "--year", str(year), "--fold-output", str(path)]
            if options.compare_weight_five:
                command.append("--compare-weight-five")
            subprocess.run(command, check=True)
            return pd.read_csv(path, dtype={"code": str})

        with ThreadPoolExecutor(max_workers=len(YEARS)) as pool:
            predictions = pd.concat(pool.map(launch, YEARS), ignore_index=True)
    assert not predictions.duplicated(["date", "code"]).any()
    if options.compare_weight_five:
        predictions, summary = extend_comparison(baseline, predictions)
        predictions.to_csv(OUTPUT / "predictions_extended.csv", index=False)
        summary.to_csv(OUTPUT / "comparison_extended.csv")
        print(summary.filter(regex=r"^(events|hits|brier_)").round(4).to_string(), flush=True)
        return
    summary = summarize(predictions)
    predictions.to_csv(OUTPUT / "predictions.csv", index=False)
    summary.to_csv(OUTPUT / "comparison.csv")
    print(summary.round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
