import argparse
import gc
import json
import os
from pathlib import Path
import re


RUN_DIR = Path(__file__).resolve().parent
PROJECT = RUN_DIR.parent
NOTEBOOK_DIR = PROJECT / "ipynb"

os.environ.update(
    PREP_SOURCE="marcap",
    MPLBACKEND="Agg",
    MPLCONFIGDIR=str(RUN_DIR / ".matplotlib"),
    OMP_NUM_THREADS="4",
    MKL_NUM_THREADS="4",
)
os.chdir(RUN_DIR)


def matching_cells(pattern):
    (notebook,) = NOTEBOOK_DIR.glob(pattern)
    return notebook, json.loads(notebook.read_text(encoding="utf-8-sig"))["cells"]


def run_cells(pattern, indices, replacements, scope):
    notebook, cells = matching_cells(pattern)
    for index in indices:
        print(f"[{notebook.name} cell {index}]", flush=True)
        source = "".join(cells[index]["source"])
        for old, new in replacements.get(index, []):
            source, count = re.subn(old, lambda _: new, source, count=1, flags=re.MULTILINE)
            if count != 1:
                raise RuntimeError(f"{notebook.name} cell {index} changed: {old}")
        exec(compile(source, f"{notebook.name}:cell-{index}", "exec"), scope)


def load_kospi(cfg):
    import pandas as pd

    files = sorted(Path("index").glob("*.csv"))
    if len(files) != 13:
        raise ValueError(f"Expected 13 index files, found {len(files)}")
    index = pd.concat(
        pd.read_csv(file, usecols=["Date", "Close"], parse_dates=["Date"])
        for file in files
    ).set_index("Date")["Close"].sort_index()
    if not index.index.is_unique or not (index > 0).all():
        raise ValueError("Invalid KOSPI index observations")
    return index.loc[cfg["START"]:cfg["END"]].rename("mkt")


def prepare(raw_features_only=False):
    scope = {"load_kospi": load_kospi, "gc": gc}
    _, notebook_cells = matching_cells("01*.ipynb")
    (settings,) = [i for i, cell in enumerate(notebook_cells) if "CFG = dict(" in "".join(cell["source"])]
    cells = [settings, 4, 8, 10, 12, 14, 16, 18]
    if not raw_features_only:
        cells.extend([20, 22])
    run_cells(
        "01*.ipynb",
        cells,
        {
            settings: [(r'^OUT = CFG\["OUT_DIR"\]$', 'CFG["OUT_DIR"] = "data"\nCFG["MARCAP_DIR"] = "marcap"\nOUT = CFG["OUT_DIR"]')],
            16: [
                (r'^            "mfe": mfe,.*$',
                 """            "mfe": mfe,
            "close_peak_return": np.expm1(pc.max(axis=1)),
            # Compare before conversion to float32 and include exact threshold ties.
            "close_hit_30": pc.max(axis=1) >= np.log1p(cfg["SUCCESS_UP"]) - 1e-12,"""),
            ],
            18: [
                (r"^    raw, names = fetch_marcap\(CFG\); raw = back_adjust\(raw\); mkt = fetch_index\(CFG\)$",
                 """    raw, names = fetch_marcap(CFG)
    mkt = load_kospi(CFG)
    dates = pd.DatetimeIndex(raw["date"].unique()).sort_values()
    missing = dates.difference(mkt.index)
    if len(missing):
        raise ValueError(f"KOSPI index missing for {len(missing)} stock trading dates: {list(missing[:10])}")
    print(f"Matched KOSPI index for {len(dates)} dates, {dates[0].date()} through {dates[-1].date()}")
    raw = back_adjust(raw)"""),
                (r"^df = clean\(raw, CFG\)\nP = to_panels\(df, mkt, CFG\)\ncheck_source\(df, P, names\)$",
                 """print("Cleaning stock data.")
df = clean(raw, CFG)
del raw
gc.collect()
print("Building price panels.")
P = to_panels(df, mkt, CFG)
check_source(df, P, names)
del df
gc.collect()
print("Computing universe, features and events.")"""),
                (r"^X, C_raw, Y, meta = build_samples\(P, F, EV, U, CFG\)$",
                 """print("Building tensors.")
X, C_raw, Y, meta = build_samples(P, F, EV, U, CFG)
del P, F, EV, U
gc.collect()"""),
                (r"^print\(\"X\", X.shape, \"C\", C.shape, \"Y\", Y.shape\)$",
                 """if not all(np.isfinite(tensor).all() for tensor in (X, C, Y)):
    raise ValueError("Non-finite value in prepared tensors")
split_summary = meta.assign(
    event_close_hit=meta["is_event"] & meta["close_hit_30"]
).groupby("split").agg(
    samples=("is_event", "size"),
    events=("is_event", "sum"),
    close_hits=("close_hit_30", "sum"),
    event_close_hits=("event_close_hit", "sum"),
)
print(split_summary.to_string())
print("X", X.shape, "C", C.shape, "Y", Y.shape)"""),
            ],
            22: [
                (r'^with open\(f"\{OUT\}/config.json", "w"\) as f:', 'with open(f"{OUT}/config.json", "w", encoding="utf-8") as f:'),
            ],
        },
        scope,
    )
    if raw_features_only:
        return scope["C_raw"], scope["meta"]
    scope["split_summary"].to_csv("data/split_summary.csv")


def fit_and_evaluate():
    scope = {}
    run_cells(
        "02*.ipynb",
        [1, 2, 3, 5, 7, 9, 17, 12],
        {
            1: [
                (r"^if not os.path.exists\(NANUM\):[\s\S]+", """from matplotlib.font_manager import FontProperties
font = Path(os.environ["WINDIR"]) / "Fonts" / "malgun.ttf"
if font.exists():
    fm.fontManager.addfont(font)
    plt.rcParams["font.family"] = FontProperties(fname=font).get_name()
plt.rcParams["axes.unicode_minus"] = False
plt.show = lambda: plt.close("all")
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
"""),
            ],
            2: [
                (r"^DATA_DIR = .*", 'DATA_DIR = "data"'),
                (r"^OUT_DIR = .*", 'OUT_DIR = "results"'),
                (r"^DECODER = .*", 'DECODER = "REVERT"'),
                (r"^HIT_LOSS = .*", 'HIT_LOSS = True'),
            ],
            3: [
                (r"^hit_actual = .*", """hit_actual = meta["close_hit_30"].to_numpy(dtype=bool)
close_peak = meta["close_peak_return"].to_numpy()
away_from_threshold = np.abs(close_peak - TARGET) > 1e-6
if not np.array_equal(hit_actual[away_from_threshold], (Y[:, 0].max(1) >= thr_all)[away_from_threshold]):
    raise ValueError("Prepared labels disagree with future close paths away from the threshold")"""),
            ],
            9: [
                (r"    cs = torch.from_numpy\(cseq_all\[i:i \+ 1\]\).repeat\(n, 1, 1\).to\(device\)\n    cv = torch.from_numpy\(cvec_all\[i:i \+ 1\]\).repeat\(n, 1\).to\(device\)\n    h = model.cond\(cs, cv\)",
                 """    cs = torch.from_numpy(cseq_all[i:i + 1]).to(device)
    cv = torch.from_numpy(cvec_all[i:i + 1]).to(device)
    h = model.cond(cs, cv).expand(n, -1)"""),
                (r'^    plan = trade_plan\(R\["close"\], R\["high"\]\)$',
                 """    assert R["close"].shape == (500, 60) and np.isfinite(R["close"]).all()
    plan = trade_plan(R["close"])
    assert plan["p_hit"] == (R["close"].max(1) >= TARGET).mean()"""),
                (r'^    print\(f.*mfe.*success.*$', '    print(f"  Actual peak close: {r.close_peak_return:+.1%} | hit={bool(r.close_hit_30)}")'),
            ],
            12: [
                (r'^    print\(comp.round\(4\).to_string\(\)\)$',
                 """    print(comp.round(4).to_string())
    eval_rows = meta.iloc[sub][["date", "code", "is_event"]].copy()
    eval_rows["actual_close_hit"] = act.astype(int)
    eval_rows["p_revert"] = p_pred
    eval_rows["p_logistic"] = p_lr
    eval_rows.to_csv(f"{OUT_DIR}/{RUN}_test_predictions.csv", index=False)
    comp.to_csv(f"{OUT_DIR}/{RUN}_comparison.csv", encoding="utf-8-sig")"""),
            ],
        },
        scope,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prep", "fit"])
    options = parser.parse_args()
    {"prep": prepare, "fit": fit_and_evaluate}[options.stage]()
