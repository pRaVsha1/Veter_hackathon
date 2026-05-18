from __future__ import annotations

import argparse
import json
import shutil
import sys
import warnings
from pathlib import Path
from typing import Any

import yaml

try:
    from pandas.errors import PerformanceWarning
    warnings.filterwarnings("ignore", category=PerformanceWarning)
except Exception:
    pass

from build_sister_inputs import build_sister_inputs
from azov_source_adapter import run_source_model


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).resolve()
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return resolve_config_paths(cfg, config_path)


def _resolve_under(base: Path, value: str | Path | None) -> str | None:
    if value is None:
        return None
    p = Path(value)
    if p.is_absolute():
        return str(p)
    return str((base / p).resolve())


def resolve_config_paths(cfg: dict[str, Any], config_path: Path) -> dict[str, Any]:
    """Resolve user paths predictably.

    Data/output paths are resolved relative to paths.project_root.
    project_root itself is resolved relative to the config file.
    vendor_dir is resolved relative to the config file by default.
    """
    cfg = dict(cfg)
    paths = dict(cfg.get("paths", {}))
    config_dir = config_path.parent

    project_root_raw = paths.get("project_root", ".")
    project_root = Path(project_root_raw)
    if not project_root.is_absolute():
        project_root = (config_dir / project_root).resolve()

    for key in ["train_csv", "valid_csv", "out_dir", "cache_dir"]:
        if key in paths:
            paths[key] = _resolve_under(project_root, paths[key])

    vendor_raw = paths.get("vendor_dir", "vendor")
    paths["vendor_dir"] = _resolve_under(config_dir, vendor_raw)
    paths["project_root"] = str(project_root)
    cfg["paths"] = paths
    return cfg


def setup_vendor_path(cfg: dict[str, Any]) -> None:
    vendor_dir = Path(cfg.get("paths", {}).get("vendor_dir", "vendor"))
    if not vendor_dir.exists():
        raise FileNotFoundError(f"vendor_dir not found: {vendor_dir}")
    if str(vendor_dir) not in sys.path:
        sys.path.insert(0, str(vendor_dir))


def train_all_sources(cfg: dict[str, Any], prepared_manifest: dict[str, Any]) -> list[dict[str, Any]]:
    out_dir = Path(cfg["paths"]["out_dir"])
    pred_dir = out_dir / "base_predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    model_cfg = cfg.get("base_model", {})
    results: list[dict[str, Any]] = []

    for src in prepared_manifest.get("sources", []):
        if not src.get("is_usable"):
            print(f"Skip model training for unusable source: {src.get('source')}")
            continue
        source = src["source"]
        train_path = src["train_path"]
        valid_path = src["valid_path"]
        print(f"\n=== Train source model: {source} ===")
        result = run_source_model(
            source=source,
            train_csv=train_path,
            valid_csv=valid_path,
            out_dir=pred_dir,
            model_cfg=model_cfg,
        )
        results.append(result)

    if not results:
        raise RuntimeError("No source predictions were produced")
    with open(out_dir / "source_prediction_manifest.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Build sister NWP datasets, train exp25 base models, train neural stacker, write submission.")
    parser.add_argument("--config", default="config_sister_stack.yaml")
    parser.add_argument("--only-build-inputs", action="store_true")
    parser.add_argument("--only-train-base", action="store_true")
    parser.add_argument("--only-stacker", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    setup_vendor_path(cfg)
    out_dir = Path(cfg["paths"]["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    config_copy = out_dir / "config_used.yaml"
    try:
        shutil.copyfile(Path(args.config).resolve(), config_copy)
    except Exception:
        pass

    prepared_manifest_path = out_dir / "prepared_manifest.json"
    source_pred_manifest_path = out_dir / "source_prediction_manifest.json"

    if args.only_stacker:
        if not prepared_manifest_path.exists() or not source_pred_manifest_path.exists():
            raise FileNotFoundError("For --only-stacker need prepared_manifest.json and source_prediction_manifest.json in out_dir")
        with open(prepared_manifest_path, "r", encoding="utf-8") as f:
            prepared_manifest = json.load(f)
        with open(source_pred_manifest_path, "r", encoding="utf-8") as f:
            source_pred_meta = json.load(f)
    else:
        prepared_manifest = build_sister_inputs(cfg)
        if args.only_build_inputs:
            print(f"\nDone: prepared inputs at {Path(prepared_manifest['prepared_dir'])}")
            return
        source_pred_meta = train_all_sources(cfg, prepared_manifest)
        if args.only_train_base:
            print(f"\nDone: base predictions at {out_dir / 'base_predictions'}")
            return

    if bool(cfg.get("stacker", {}).get("enabled", True)):
        print("\n=== Train neural stacker ===")
        from stacker_model import run_stacker

        stacker_out = out_dir / "stacker"
        stacker_diag = run_stacker(source_pred_meta, prepared_manifest, stacker_out, cfg.get("stacker", {}))
        final_submission = out_dir / "submission.csv"
        shutil.copyfile(stacker_out / "submission.csv", final_submission)
        print(f"\nDone. Final submission: {final_submission}")
        print(json.dumps(stacker_diag, ensure_ascii=False, indent=2)[:4000])
    else:
        print("Stacker disabled. Base predictions were created, but no final submission was written.")


if __name__ == "__main__":
    main()
