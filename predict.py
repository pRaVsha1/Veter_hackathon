from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd

from src.pc70_core import load_model, predict_pc70, write_submission


ROOT = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run prediction with trained final PC70 weights.")
    parser.add_argument("--valid_csv", type=Path, default=ROOT / "data" / "valid_features.csv")
    parser.add_argument("--model_path", type=Path, default=ROOT / "models" / "pc70_dip_veto_model.pkl")
    parser.add_argument("--out_dir", type=Path, default=ROOT / "outputs" / "prediction")
    parser.add_argument("--reference_submission", type=Path, default=ROOT / "reference_submission.csv")
    parser.add_argument("--skip_reference_check", action="store_true")
    args = parser.parse_args()

    valid = pd.read_csv(args.valid_csv)
    artifact = load_model(args.model_path)

    pred = predict_pc70(valid, artifact)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = args.out_dir / "prediction_details.csv"
    sub_path = args.out_dir / "submission.csv"
    pred.to_csv(pred_path, index=False)
    write_submission(pred, sub_path)

    print(f"Saved prediction details: {pred_path}")
    print(f"Saved submission: {sub_path}")
    print(f"Prediction mean MW: {pred['prediction_mw'].mean():.6f}")
    print(f"Dip-veto rows: {int(pred['dip_veto_flag'].sum())}")
    print(f"Submission SHA256: {sha256(sub_path)}")

    if args.reference_submission.exists() and not args.skip_reference_check:
        gen_hash = sha256(sub_path)
        ref_hash = sha256(args.reference_submission)
        print(f"Reference SHA256: {ref_hash}")
        if gen_hash != ref_hash:
            raise SystemExit("Reference check failed: generated submission differs from packaged best submission.")
        print("Reference check: OK")


if __name__ == "__main__":
    main()
