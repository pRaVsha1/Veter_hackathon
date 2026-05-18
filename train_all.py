from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def run_step(title: str, cmd: list[str]) -> None:
    print("\n" + "=" * 88)
    print(title)
    print(" ".join(str(x) for x in cmd))
    print("=" * 88)
    subprocess.run(cmd, cwd=ROOT, check=True)


def prepare_outputs(clean: bool) -> None:
    out_dir = ROOT / "outputs"
    if clean and out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "sister_stack").mkdir(parents=True, exist_ok=True)

    packaged_cache = ROOT / "nwp_cache"
    output_cache = out_dir / "sister_stack" / "cache"
    if packaged_cache.exists() and not output_cache.exists():
        shutil.copytree(packaged_cache, output_cache)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the full PC70 7.46 pipeline from raw train/valid CSV files.")
    parser.add_argument("--no_clean", action="store_true", help="Do not delete outputs before training.")
    parser.add_argument("--check_reference", action="store_true", help="Fail if final submission differs from reference_submission.csv.")
    parser.add_argument("--python", default=sys.executable, help="Python executable used for subprocesses.")
    args = parser.parse_args()

    prepare_outputs(clean=not args.no_clean)

    py = args.python
    run_step(
        "1/5 Train four source CatBoost pipelines and build source predictions",
        [
            py,
            str(ROOT / "sister_stack_experiment_blocks" / "run_sister_stacking.py"),
            "--config",
            str(ROOT / "configs" / "full_sister_stack.yaml"),
        ],
    )

    run_step(
        "2/5 Train wind-delta/precurve models and WD40 ridge stack",
        [
            py,
            str(ROOT / "wind_delta_experiments" / "run_wind_delta_experiments.py"),
            "--sister_stack_dir",
            str(ROOT / "outputs" / "sister_stack"),
            "--out_dir",
            str(ROOT / "outputs" / "wind_delta"),
            "--experiments",
            "WD00_fixed_best_reference",
            "WD30_histgbm_delta_per_source",
            "WD40_four_precurve_predictions_e2ridge",
            "WD54_blend_with_champion",
            "--no_auto_iterations",
            "--seed",
            "42",
        ],
    )

    run_step(
        "3/5 Build the BT10 champion candidate used by PC70",
        [
            py,
            str(ROOT / "advanced_stacker_experiments" / "run_breakthrough_experiments.py"),
            "--sister_stack_dir",
            str(ROOT / "outputs" / "sister_stack"),
            "--wind_delta_dir",
            str(ROOT / "outputs" / "wind_delta"),
            "--out_dir",
            str(ROOT / "outputs" / "breakthrough_fixed"),
            "--experiments",
            "BT10",
            "--seed",
            "42",
        ],
    )

    run_step(
        "4/5 Reproduce the PC70 final correction submission",
        [
            py,
            str(ROOT / "advanced_stacker_experiments" / "run_precurve_245_stacker_experiments.py"),
            "--sister_stack_dir",
            str(ROOT / "outputs" / "sister_stack"),
            "--precurve_dir",
            str(ROOT / "outputs" / "wind_delta"),
            "--wind_delta_dir",
            str(ROOT / "outputs" / "wind_delta"),
            "--champion_dir",
            str(ROOT / "outputs" / "breakthrough_fixed" / "BT10_G0_a020"),
            "--out_dir",
            str(ROOT / "outputs" / "precurve_245"),
            "--experiments",
            "PC70_dip_veto_for_precurve_positive_correction",
            "--strict_feature_count",
            "--seed",
            "42",
        ],
    )

    export_cmd = [
        py,
        str(ROOT / "export_final_pc70_model.py"),
        "--sister_stack_dir",
        str(ROOT / "outputs" / "sister_stack"),
        "--precurve_dir",
        str(ROOT / "outputs" / "wind_delta"),
        "--wind_delta_dir",
        str(ROOT / "outputs" / "wind_delta"),
        "--champion_dir",
        str(ROOT / "outputs" / "breakthrough_fixed" / "BT10_G0_a020"),
        "--out_dir",
        str(ROOT / "outputs" / "final_model"),
    ]
    if not args.check_reference:
        export_cmd.append("--skip_reference_check")
    run_step("5/5 Export final PC70 model weights and final submission", export_cmd)

    print("\nTraining finished.")
    print(f"Final submission: {ROOT / 'outputs' / 'final_model' / 'submission.csv'}")
    print(f"Final model: {ROOT / 'outputs' / 'final_model' / 'models' / 'pc70_dip_veto_model.pkl'}")


if __name__ == "__main__":
    main()
