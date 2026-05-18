from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import submit_and_capture_score as submitter


DEFAULT_SUBMIT_PY = (
    "data/sister_stack/runs/breakthrough_fixed/"
    "BT11_comp_only_G1_a020/submit.py"
)


def has_score(exp_dir: Path) -> bool:
    score_log = exp_dir / "leaderboard_scores.csv"
    if not score_log.exists():
        return False
    try:
        with score_log.open("r", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    except Exception:
        return False
    return any(str(row.get("score", "")).strip() for row in rows)


def resolve_experiment_dirs(args) -> list[Path]:
    dirs: list[Path] = []
    for item in args.experiment_dirs or []:
        dirs.append(Path(item))

    if args.summary_csv:
        summary = Path(args.summary_csv)
        rows = []
        with summary.open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if not row.get("experiment_id"):
                    continue
                try:
                    row["_sort_metric"] = float(row.get(args.sort_column, "nan"))
                except ValueError:
                    row["_sort_metric"] = float("inf")
                rows.append(row)
        rows.sort(key=lambda r: r["_sort_metric"], reverse=args.sort_desc)
        if args.top_n is not None:
            rows = rows[: int(args.top_n)]
        base = summary.parent
        for row in rows:
            if row.get("submission_path"):
                dirs.append(Path(row["submission_path"]).parent)
            else:
                dirs.append(base / row["experiment_id"])

    seen: set[Path] = set()
    unique: list[Path] = []
    for exp_dir in dirs:
        exp_dir = exp_dir.resolve()
        if exp_dir in seen:
            continue
        seen.add(exp_dir)
        unique.append(exp_dir)
    return unique


def submit_one(exp_dir: Path, args, url: str, token: str) -> dict[str, Any]:
    submission = exp_dir / "submission.csv"
    if not submission.exists():
        raise FileNotFoundError(f"No submission.csv in {exp_dir}")

    submission_info = submitter.validate_submission_csv(submission)
    order_info = submitter.validate_row_order(exp_dir, Path(args.sister_stack_dir))
    if order_info.get("row_order_check") == "mismatch" and not args.allow_order_mismatch:
        raise SystemExit(
            f"Row-order check failed for {exp_dir.name}. "
            + json.dumps(order_info, ensure_ascii=False)
        )

    print(f"[submit] {exp_dir.name}")
    print(f"[check] rows={submission_info['submission_rows']} order={order_info.get('row_order_check')}")
    response = submitter.submit_file(url, token, submission, args.timeout)
    response.raise_for_status()
    post_payload = response.json()
    answer_id = submitter.latest_answer_id(post_payload)
    print(f"[wait] answer_id={answer_id}")

    score, score_key, answer, payload = submitter.wait_for_answer_score(
        url,
        token,
        answer_id,
        args.timeout,
        args.poll_seconds,
        args.poll_interval,
    )
    print(f"[score] {exp_dir.name}: {score}")

    record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "experiment_id": exp_dir.name,
        "submission_path": str(submission),
        "answer_id": answer_id,
        "status_code": response.status_code,
        "score": score,
        "score_key": score_key,
        "answer_json": answer,
        "response_json": payload,
        "row_order": order_info,
        "submission_info": submission_info,
    }
    response_path = submitter.save_response(exp_dir, record)
    record["response_path"] = str(response_path)
    submitter.update_score_tables(exp_dir, record)
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment_dirs", nargs="*")
    parser.add_argument("--summary_csv")
    parser.add_argument("--top_n", type=int)
    parser.add_argument("--sort_column", default="full_oof_nmae")
    parser.add_argument("--sort_desc", action="store_true")
    parser.add_argument("--skip_scored", action="store_true")
    parser.add_argument("--submit_py", default=DEFAULT_SUBMIT_PY)
    parser.add_argument("--sister_stack_dir", default=submitter.DEFAULT_SISTER_STACK_DIR)
    parser.add_argument("--url")
    parser.add_argument("--access_token")
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--poll_seconds", type=int, default=240)
    parser.add_argument("--poll_interval", type=int, default=5)
    parser.add_argument("--allow_order_mismatch", action="store_true")
    args = parser.parse_args()

    submit_py = Path(args.submit_py)
    url_from_file, token_from_file = submitter.read_submit_py_config(submit_py)
    url = args.url or url_from_file or submitter.DEFAULT_URL
    token = args.access_token or token_from_file
    if not token:
        raise SystemExit("No access token. Pass --access_token or --submit_py.")

    records: list[dict[str, Any]] = []
    for exp_dir in resolve_experiment_dirs(args):
        if args.skip_scored and has_score(exp_dir):
            print(f"[skip] {exp_dir.name}: already has leaderboard score")
            continue
        records.append(submit_one(exp_dir, args, url, token))

    print("[done]")
    for record in records:
        print(f"{record['experiment_id']},{record['answer_id']},{record['score']}")


if __name__ == "__main__":
    main()
