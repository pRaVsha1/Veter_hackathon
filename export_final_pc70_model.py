from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

ROOT = Path(__file__).resolve().parent
ADV_DIR = ROOT / "advanced_stacker_experiments"
if str(ADV_DIR) not in sys.path:
    sys.path.insert(0, str(ADV_DIR))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_precurve_245_stacker_experiments import TARGET_COL, TIME_COL, build_feature_store  # noqa: E402
from src.pc70_core import fit_pc70_model, predict_pc70, save_model, write_submission  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _col(frame: pd.DataFrame, name: str) -> pd.Series:
    if name not in frame.columns:
        raise KeyError(f"Missing required column: {name}")
    return frame[name]


def build_pc70_feature_frames(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    store_args = SimpleNamespace(
        sister_stack_dir=str(args.sister_stack_dir),
        precurve_dir=str(args.precurve_dir),
        wind_delta_dir=str(args.wind_delta_dir),
        champion_dir=str(args.champion_dir),
        sources=args.sources,
    )
    store = build_feature_store(store_args)

    train_base = store["train"].reset_index(drop=True)
    valid_base = store["valid"].reset_index(drop=True)
    train_scalar = store["groups_train"]["pc_scalar"].reset_index(drop=True)
    valid_scalar = store["groups_valid"]["pc_scalar"].reset_index(drop=True)

    train = pd.DataFrame(
        {
            "timestamp": _col(train_base, TIME_COL),
            "target_mw": _col(train_base, TARGET_COL),
            "champion_pred_mw": _col(train_base, "champion_pred_mw"),
            "pred_wd40_mw": _col(train_base, "pred_wd40_mw"),
            "source_pred_mean": _col(train_base, "source_pred_mean"),
            "source_pred_std": _col(train_base, "source_pred_std"),
            "source_pred_range": _col(train_base, "source_pred_range"),
            "rews_mean": _col(train_base, "rews_mean"),
            "pc__delta_pred_mean": _col(train_scalar, "pc__delta_pred_mean"),
            "pc__delta_v_abs_mean": _col(train_scalar, "pc__delta_v_abs_mean"),
            "pc__gate_ramp_5_12": _col(train_scalar, "pc__gate_ramp_5_12"),
        }
    )
    valid = pd.DataFrame(
        {
            "timestamp": _col(valid_base, TIME_COL),
            "champion_pred_mw": _col(valid_base, "champion_pred_mw"),
            "pred_wd40_mw": _col(valid_base, "pred_wd40_mw"),
            "source_pred_mean": _col(valid_base, "source_pred_mean"),
            "source_pred_std": _col(valid_base, "source_pred_std"),
            "source_pred_range": _col(valid_base, "source_pred_range"),
            "rews_mean": _col(valid_base, "rews_mean"),
            "pc__delta_pred_mean": _col(valid_scalar, "pc__delta_pred_mean"),
            "pc__delta_v_abs_mean": _col(valid_scalar, "pc__delta_v_abs_mean"),
            "pc__gate_ramp_5_12": _col(valid_scalar, "pc__gate_ramp_5_12"),
        }
    )
    return train, valid


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and train the final PC70 layer from full pipeline artifacts.")
    parser.add_argument("--sister_stack_dir", type=Path, default=ROOT / "outputs" / "sister_stack")
    parser.add_argument("--precurve_dir", type=Path, default=ROOT / "outputs" / "wind_delta")
    parser.add_argument("--wind_delta_dir", type=Path, default=ROOT / "outputs" / "wind_delta")
    parser.add_argument("--champion_dir", type=Path, default=ROOT / "outputs" / "breakthrough_fixed" / "BT10_G0_a020")
    parser.add_argument("--out_dir", type=Path, default=ROOT / "outputs" / "final_model")
    parser.add_argument("--sources", default="competition_openmeteo,gfs_global,icon_global,gem_global")
    parser.add_argument("--reference_submission", type=Path, default=ROOT / "reference_submission.csv")
    parser.add_argument("--skip_reference_check", action="store_true")
    args = parser.parse_args()

    train, valid = build_pc70_feature_frames(args)

    data_dir = args.out_dir / "data"
    models_dir = args.out_dir / "models"
    data_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    train_path = data_dir / "train_features.csv"
    valid_path = data_dir / "valid_features.csv"
    train.to_csv(train_path, index=False)
    valid.to_csv(valid_path, index=False)

    artifact = fit_pc70_model(train)
    model_path = models_dir / "pc70_dip_veto_model.pkl"
    meta_path = models_dir / "pc70_dip_veto_model_meta.json"
    save_model(artifact, model_path)
    meta = {k: v for k, v in artifact.items() if k != "classifier"}
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    pred = predict_pc70(valid, artifact)
    pred_path = args.out_dir / "prediction_details.csv"
    sub_path = args.out_dir / "submission.csv"
    pred.to_csv(pred_path, index=False)
    write_submission(pred, sub_path)

    print(f"Saved final train features: {train_path}")
    print(f"Saved final valid features: {valid_path}")
    print(f"Saved final model: {model_path}")
    print(f"Saved final metadata: {meta_path}")
    print(f"Saved prediction details: {pred_path}")
    print(f"Saved submission: {sub_path}")
    print(f"Dip-veto positive labels: {artifact['label_positive_count']}")
    print(f"Dip-veto valid rows: {int(pred['dip_veto_flag'].sum())}")
    print(f"Submission SHA256: {sha256(sub_path)}")

    if args.reference_submission.exists() and not args.skip_reference_check:
        ref_hash = sha256(args.reference_submission)
        gen_hash = sha256(sub_path)
        print(f"Reference SHA256: {ref_hash}")
        if ref_hash != gen_hash:
            raise SystemExit("Reference check failed: generated submission differs from packaged best submission.")
        print("Reference check: OK")


if __name__ == "__main__":
    main()
