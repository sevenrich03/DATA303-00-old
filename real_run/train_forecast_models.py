"""Save the fixed REVERT, logistic regression and preprocessing for new forecasts."""

import json

from show_case import EVENT_WEIGHT, FORECASTS, TARGET
from walk_forward import RUN_DIR, fold_data, fold_features, train_revert

import numpy as np
from sklearn.linear_model import LogisticRegression
import torch


BUNDLE = RUN_DIR / "results" / "forecast_models.pt"


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    adjustment = json.loads((FORECASTS / "frozen_adjustment.json").read_text(encoding="utf-8"))
    first_test_year = adjustment["first_test_year"]
    train_end = f"{first_test_year - 1}-12-31"
    meta, train, _, tensors = fold_data(first_test_year, final_test=True)
    _, _, _, features, _, scaler = fold_features(first_test_year, final_test=True)
    np.testing.assert_array_equal(features[train], tensors[2][train])
    cfg = json.loads((RUN_DIR / "data" / "config.json").read_text(encoding="utf-8"))["cfg"]
    assert meta.loc[train, "date_end"].max().strftime("%Y-%m-%d") <= train_end
    weights = np.where(meta.loc[train, "is_event"], EVENT_WEIGHT, 1.0)
    logistic = LogisticRegression(max_iter=2000)
    logistic.fit(features[train], meta.loc[train, "close_hit_30"], sample_weight=weights)
    scope = train_revert(first_test_year, True, train, tensors, meta, hit_weight=adjustment["lambda"])
    bundle = {
        "model": scope["model"].state_dict(),
        "architecture": {key: scope[key] for key in ("H", "SEQ_CH", "VEC_DIM", "LATENT_DIM", "HIDDEN", "N_PATHS")},
        "logistic": {"coef": logistic.coef_[0].tolist(), "intercept": float(logistic.intercept_[0])},
        "target": TARGET,
        "scaler": scaler,
        "data_config": cfg,
        "adjustment": adjustment,
        "training_end": train_end,
        "training_rows": int(train.sum()),
        "epochs": scope["EPOCHS"],
    }
    BUNDLE.parent.mkdir(exist_ok=True)
    temporary = BUNDLE.with_suffix(".tmp")
    torch.save(bundle, temporary)
    temporary.replace(BUNDLE)
    print(f"Saved models trained on {train.sum():,} samples to {BUNDLE}.", flush=True)


if __name__ == "__main__":
    main()
