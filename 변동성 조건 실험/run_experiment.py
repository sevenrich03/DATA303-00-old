"""Compare the exported ABS and VOL cohorts without changing the original project."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
RESULTS = HERE / "results"
DEPENDENCIES = HERE / ".deps"
if DEPENDENCIES.is_dir():
    sys.path.insert(0, str(DEPENDENCIES))
os.environ.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", PYTHONUTF8="1")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


ARMS = {"ABS15": ("ABS", 15), "VOL15": ("VOL", 15), "VOL17": ("VOL", 17)}
HIT_WEIGHT = 20.0
TARGET = 0.30
TAIL = 0.10
TIE_TOLERANCE = 1e-7  # The exported close paths were rounded to float32.
KEYS = ["date", "code"]


def source_path(name):
    pattern = "data-20261206*/data" if name == "ABS" else "data_vol-20261206*/data_vol"
    (folder,) = PROJECT.glob(pattern)
    return folder


def metadata(folder):
    meta = pd.read_csv(folder / "meta.csv", dtype={"code": str})
    assert not meta.duplicated(KEYS).any() and meta["scale"].gt(0).all()
    assert meta.loc[meta["split"].eq("train"), "date_end"].le("2022-12-31").all()
    assert meta.loc[meta["split"].eq("val"), "date"].gt("2022-12-31").all()
    assert meta.loc[meta["split"].eq("val"), "date_end"].le("2023-12-31").all()
    assert meta.loc[meta["split"].eq("test"), "date"].gt("2023-12-31").all()
    return meta


def load_notebook(headline, feature_count, output):
    (path,) = PROJECT.glob("*/02_cvae_train.ipynb")
    notebook = json.loads(path.read_text(encoding="utf-8-sig"))["cells"]
    scope = {
        "Path": Path, "math": math, "np": np, "torch": torch, "nn": nn, "F": F,
        "device": torch.device("cpu"), "set_seed": torch.manual_seed,
        "X_SHAPE": (1, 60), "SEQ_CH": 4, "VEC_DIM": feature_count, "H": 60,
    }
    for index in (2, 5):
        source = "".join(notebook[index]["source"])
        if index == 2:
            for key, value in {
                "DATA_DIR": repr(str(PROJECT)), "OUT_DIR": repr(str(output)), "DECODER": repr("REVERT"),
                "HIT_LOSS": "True", "LAMBDA_HIT": str(HIT_WEIGHT),
            }.items():
                source, matches = re.subn(rf"^{key} = .*$", lambda _: f"{key} = {value}", source, flags=re.M)
                assert matches == 1, key
        exec(compile(source, f"{path.name}:cell-{index}", "exec"), scope)
    assert scope["TARGET"] == TARGET and scope["N_PATHS"] == 500
    print(f"{headline}: {feature_count} condition inputs, {scope['EPOCHS']} epochs, "
          f"lambda={HIT_WEIGHT:g}.", flush=True)
    return scope


def train(scope, past, condition, close, depth, threshold, label, weights, train_rows, headline):
    model = scope["model"]
    seed = scope["SEED"]
    dataset = TensorDataset(*(torch.from_numpy(values[train_rows]) for values in (
        close, past, condition, depth, threshold, label, weights,
    )))
    batches = DataLoader(dataset, batch_size=scope["BATCH_SIZE"], shuffle=True, drop_last=True,
                         generator=torch.Generator().manual_seed(seed))
    epochs = scope["EPOCHS"]
    warmup = epochs * len(batches) * scope["BETA_WARMUP"]
    optimizer = torch.optim.Adam(model.parameters(), lr=scope["LR"])
    hit_rng = torch.Generator().manual_seed(seed + 1)
    step, started, history = 0, time.perf_counter(), []
    for epoch in range(1, epochs + 1):
        total = 0.0
        model.train()
        for actual, seq, vector, drawdown, limit, hit, weight in batches:
            beta = min(1.0, step / warmup)
            step += 1
            out, mu, logvar, h = model(actual, seq, vector)
            reconstruction = scope["recon_nll"](actual, out, drawdown)
            kl = scope["kl_term"](mu, logvar)
            weight = weight / weight.sum()
            with torch.random.fork_rng(devices=[]):
                torch.set_rng_state(hit_rng.get_state())
                p = scope["soft_hit_prob"](h, drawdown, limit)
                hit_rng.set_state(torch.get_rng_state())
            loss = (weight * (reconstruction + beta * (kl + HIT_WEIGHT * (p - hit).square()))).sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        average = total / len(batches)
        assert math.isfinite(average)
        history.append({"epoch": epoch, "train_loss": average})
        print(f"{headline} epoch {epoch}/{epochs}: {average:.4f} ({time.perf_counter()-started:.0f}s)", flush=True)
    model.eval()
    return history


def paired_seed(date, code):
    digest = hashlib.blake2b(f"{date}/{code}".encode(), digest_size=4).digest()
    return int.from_bytes(digest, "little")


def path_scores(scope, past, condition, depth, scale, close, row):
    model = scope["model"]
    count = scope["N_PATHS"]
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(paired_seed(row.date, row.code))
        h = model.cond(torch.from_numpy(past[None]), torch.from_numpy(condition[None]))
        out = model.decode(torch.randn(count, scope["LATENT_DIM"]), h.expand(count, -1))
        paths, _ = scope["decode_paths"](out, torch.full((count,), float(depth), dtype=torch.float32))
    forecast = np.expm1(paths.numpy().astype(np.float64) * scale)
    actual = np.expm1(close.astype(np.float64) * scale)
    assert forecast.shape == (500, 60) and np.isfinite(forecast).all()
    lower, upper = np.quantile(forecast, [TAIL, 1 - TAIL], axis=0)
    q10 = float(np.quantile(forecast.min(axis=1), TAIL))
    low = float(actual.min())
    error = low - q10
    return {
        "p_revert": float((forecast.max(axis=1) >= TARGET).mean()),
        "actual_low": low,
        "low_q10": q10,
        "below_q10": low < q10,
        "low_pinball": max(TAIL * error, (TAIL - 1) * error),
        "coverage_80": float(((actual >= lower) & (actual <= upper)).mean()),
    }


def run_arm(headline):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    sample, feature_count = ARMS[headline]
    source = source_path(sample)
    meta = metadata(source)
    config = json.loads((source / "config.json").read_text(encoding="utf-8-sig"))
    abs_config = json.loads((source_path("ABS") / "config.json").read_text(encoding="utf-8-sig"))
    assert config["scaler"]["feats"][:15] == abs_config["scaler"]["feats"]
    output = RESULTS / headline
    output.mkdir(parents=True, exist_ok=True)
    with np.load(source / "dataset.npz", allow_pickle=False) as data:
        past = data["X"]
        condition = np.ascontiguousarray(data["C"][:, :feature_count])
        close = data["Y"][:, :1].copy()
    assert past.shape == (len(meta), 4, 120) and close.shape == (len(meta), 1, 60)
    assert len(condition) == len(meta) and condition.shape[1] == feature_count
    scale = meta.scale.to_numpy(dtype=np.float64)
    depth = (meta.dd_log.to_numpy() / scale).astype(np.float32)
    threshold = (np.log1p(TARGET) / scale).astype(np.float32)
    label = ((close[:, 0].max(axis=1).astype(np.float64) * scale)
             >= np.log1p(TARGET) - TIE_TOLERANCE).astype(np.float32)
    native_events = meta.is_event.to_numpy()
    train_rows = meta.split.eq("train").to_numpy()
    eval_rows = np.flatnonzero(native_events & meta.split.isin(["val", "test"]).to_numpy())
    scope = load_notebook(headline, feature_count, output)
    weights = np.where(native_events, scope["EVENT_WEIGHT"], 1.0).astype(np.float32)
    history = train(scope, past, condition, close, depth, threshold, label, weights, train_rows, headline)
    pd.DataFrame(history).to_csv(output / "training.csv", index=False)
    torch.save(scope["model"].state_dict(), output / "model.pt")

    logistic = LogisticRegression(max_iter=2000)
    with threadpool_limits(limits=2):
        logistic.fit(condition[train_rows], label[train_rows], sample_weight=weights[train_rows])
        p_lr = logistic.predict_proba(condition[eval_rows])[:, 1]
    rows = []
    for i, p in zip(eval_rows, p_lr):
        row = meta.iloc[i]
        metrics = path_scores(scope, past[i], condition[i], depth[i], scale[i], close[i, 0], row)
        rows.append({"arm": headline, "split": row.split, "date": row.date, "date_end": row.date_end,
                     "code": row.code, "actual_hit": int(label[i]), "p_logistic": p, **metrics})
    pd.DataFrame(rows).to_csv(output / "predictions.csv", index=False)
    (output / "settings.json").write_text(json.dumps({
        "data": str(source.relative_to(PROJECT)), "features": config["scaler"]["feats"][:feature_count],
        "training_rows": int(train_rows.sum()), "training_events": int((train_rows & native_events).sum()),
        "decoder": "REVERT", "hit_loss_weight": HIT_WEIGHT, "target": TARGET,
        "epochs": scope["EPOCHS"], "checkpoint": "final_epoch", "batch_size": scope["BATCH_SIZE"],
        "seed": scope["SEED"], "sample_weight_for_events": scope["EVENT_WEIGHT"],
        "python": sys.version.split()[0], "torch": str(torch.__version__),
    }, indent=2) + "\n", encoding="utf-8")
    print(f"{headline}: saved predictions for {len(rows)} candidates.", flush=True)


def market_cohorts():
    events = {}
    for name in ("ABS", "VOL"):
        frame = metadata(source_path(name))
        events[name] = {split: set(rows[KEYS].itertuples(index=False, name=None))
                        for split, rows in frame[frame.is_event].groupby("split")}
    overlap = []
    for split, a in events["ABS"].items():
        b = events["VOL"][split]
        overlap.append({"split": split, "abs": len(a), "vol": len(b), "both": len(a & b),
                        "abs_only": len(a - b), "vol_only": len(b - a)})
    return events, pd.DataFrame(overlap)


def metric_row(arm, split, cohort, frame):
    actual = frame.actual_hit
    result = {
        "arm": arm, "split": split, "cohort": cohort, "cases": len(frame), "hits": int(actual.sum()),
        "coverage_80": frame.coverage_80.mean(), "below_q10_count": int(frame.below_q10.sum()),
        "below_q10_rate": frame.below_q10.mean(), "low_pinball": frame.low_pinball.mean(),
    }
    for model in ("revert", "logistic"):
        prediction = frame[f"p_{model}"]
        result[f"brier_{model}"] = ((prediction - actual) ** 2).mean()
        result[f"auc_{model}"] = roc_auc_score(actual, prediction) if actual.nunique() > 1 else float("nan")
    return result


def summarize():
    events, overlap = market_cohorts()
    tab = []
    shared = {}
    for arm, (sample, _) in ARMS.items():
        data = pd.read_csv(RESULTS / arm / "predictions.csv", dtype={"code": str})
        for split, frame in data.groupby("split"):
            keyed = frame.set_index(KEYS, verify_integrity=True)
            common = events["ABS"][split] & events["VOL"][split]
            assert set(keyed.index) == events[sample][split]
            paired = keyed.loc[sorted(common)]
            known = paired[["actual_hit", "actual_low", "date_end"]]
            if split in shared:
                pd.testing.assert_frame_equal(known, shared[split], rtol=1e-7, atol=1e-7)
            else:
                shared[split] = known
            tab.append(metric_row(arm, split, "native", frame))
            tab.append(metric_row(arm, split, "shared", paired))
    results = pd.DataFrame(tab)
    results.to_csv(RESULTS / "comparison.csv", index=False)
    overlap.to_csv(RESULTS / "cohort_overlap.csv", index=False)
    print(overlap.to_string(index=False))
    print(results[results.split.eq("test")].round(4).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--summary-only", action="store_true")
    options = parser.parse_args()
    if options.arm:
        run_arm(options.arm)
        return
    if not options.summary_only:
        with ThreadPoolExecutor(max_workers=len(ARMS)) as workers:
            def launch(arm):
                subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), "--arm", arm], check=True,
                               cwd=HERE)
            list(workers.map(launch, ARMS))
    summarize()


if __name__ == "__main__":
    main()
