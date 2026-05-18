from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

import run_breakthrough_experiments as breakthrough
import submit_and_capture_score as submitter


DEFAULT_SUBMIT_PY = (
    "data/sister_stack/runs/breakthrough_fixed/"
    "BT11_comp_only_G1_a020/submit.py"
)


def load_submit_credentials(submit_py: Path, url_arg: str | None, token_arg: str | None) -> tuple[str, str]:
    url_from_file, token_from_file = submitter.read_submit_py_config(submit_py)
    url = url_arg or url_from_file or submitter.DEFAULT_URL
    token = token_arg or token_from_file
    if not token:
        raise SystemExit(
            "No access token. Pass --access_token or point --submit_py to a file with ACCESS_TOKEN."
        )
    return url, token


def submit_row(row: dict[str, Any], args, url: str, token: str) -> tuple[dict[str, Any], dict[str, Any]]:
    row = row.copy()
    experiment_id = str(row["experiment_id"])
    submission = Path(row["submission_path"])
    exp_dir = submission.parent

    submission_info = submitter.validate_submission_csv(submission)
    order_info = submitter.validate_row_order(exp_dir, Path(args.sister_stack_dir))
    if order_info.get("row_order_check") == "mismatch" and not args.allow_order_mismatch:
        raise SystemExit(
            f"Row-order check failed for {experiment_id}. Refusing to submit. "
            + json.dumps(order_info, ensure_ascii=False)
        )

    print(f"[submit] {experiment_id}")
    print(f"[submit] file={submission}")
    print(f"[submit] row_order={json.dumps(order_info, ensure_ascii=False)}")
    print(f"[submit] stats={json.dumps(submission_info, ensure_ascii=False)}")

    response = submitter.submit_file(url, token, submission, args.timeout)
    print(f"[submit] status={response.status_code}")
    response.raise_for_status()
    post_payload = response.json()
    answer_id = submitter.latest_answer_id(post_payload)
    print(f"[submit] answer_id={answer_id}; waiting for leaderboard score...")

    score, score_key, answer, payload = submitter.wait_for_answer_score(
        url,
        token,
        answer_id,
        args.timeout,
        args.poll_seconds,
        args.poll_interval,
    )
    print(f"[score] {experiment_id}: {score} ({score_key})")

    record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "experiment_id": experiment_id,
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
    response_path.write_text(json.dumps(record, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    row["leaderboard_score_pct"] = score
    row["answer_id"] = answer_id
    row["score_key"] = score_key
    row["response_path"] = str(response_path)
    return row, record


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sister_stack_dir", default=breakthrough.DEFAULT_SISTER_STACK_DIR)
    parser.add_argument("--wind_delta_dir", default=breakthrough.DEFAULT_WIND_DELTA_DIR)
    parser.add_argument("--out_dir", default="data/sister_stack/runs/breakthrough")
    parser.add_argument("--sources", default="competition,gfs,icon,gem")
    parser.add_argument(
        "--experiments",
        nargs="*",
        default=["BT10", "BT11", "BT12", "BT20", "BT21", "BT22"],
    )
    parser.add_argument("--baseline", default=breakthrough.DEFAULT_BASELINE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--full_grid", action="store_true")
    parser.add_argument("--submit_py", default=DEFAULT_SUBMIT_PY)
    parser.add_argument("--url")
    parser.add_argument("--access_token")
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--poll_seconds", type=int, default=240)
    parser.add_argument("--poll_interval", type=int, default=5)
    parser.add_argument("--allow_order_mismatch", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)

    submit_py = Path(args.submit_py)
    url, token = load_submit_credentials(submit_py, args.url, args.access_token)
    ctx = breakthrough.load_context(args)
    experiments = breakthrough.parse_experiments(args.experiments)

    all_rows: list[dict[str, Any]] = []
    for exp in experiments:
        print(f"[group] running {exp}")
        raw_rows = breakthrough.run_experiment_group(ctx, exp, args)
        scored_rows: list[dict[str, Any]] = []
        records: list[tuple[Path, dict[str, Any]]] = []
        for row in raw_rows:
            if row.get("submission_path"):
                scored, record = submit_row(row, args, url, token)
                scored_rows.append(scored)
                records.append((Path(scored["submission_path"]).parent, record))
            else:
                scored_rows.append(row)

        breakthrough.append_summary(ctx.out_dir, scored_rows)
        for exp_dir, record in records:
            submitter.update_score_tables(exp_dir, record)
        all_rows.extend(scored_rows)
        print(f"[group] finished {exp}: {len(scored_rows)} row(s)")

    print(f"Done. Summary: {ctx.out_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
