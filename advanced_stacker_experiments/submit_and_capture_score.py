from __future__ import annotations

import argparse
import ast
import csv
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import requests


TIME_COL = "METEOFORECASTHOUR_OPENM_Datetime"
DEFAULT_URL = "https://hackathon.thothex.com/backend/hackathons/81/tasks/35/answer"
DEFAULT_SISTER_STACK_DIR = "sister_stacking_best_7517_solution_20260516_02/data/sister_stack"


SCORE_KEY_RE = re.compile(r"(score|nmae|mae|metric|result)", re.IGNORECASE)
TOKEN_ASSIGN_RE = re.compile(r"^\s*ACCESS_TOKEN\s*=\s*(.+?)\s*$", re.MULTILINE)
URL_ASSIGN_RE = re.compile(r"^\s*URL\s*=\s*(.+?)\s*$", re.MULTILINE)


def parse_python_string_assignment(text: str, regex: re.Pattern[str]) -> str | None:
    match = regex.search(text)
    if not match:
        return None
    try:
        value = ast.literal_eval(match.group(1))
    except Exception:
        return None
    return value if isinstance(value, str) else None


def read_submit_py_config(submit_py: Path) -> tuple[str | None, str | None]:
    if not submit_py.exists():
        return None, None
    text = submit_py.read_text(encoding="utf-8", errors="replace")
    return parse_python_string_assignment(text, URL_ASSIGN_RE), parse_python_string_assignment(text, TOKEN_ASSIGN_RE)


def resolve_paths(args) -> tuple[Path, Path, Path | None]:
    if args.experiment_dir:
        exp_dir = Path(args.experiment_dir)
    elif args.submission:
        exp_dir = Path(args.submission).resolve().parent
    else:
        raise SystemExit("Pass --experiment_dir or --submission")

    submission = Path(args.submission) if args.submission else exp_dir / "submission.csv"
    submit_py = Path(args.submit_py) if args.submit_py else exp_dir / "submit.py"
    return exp_dir, submission, submit_py if submit_py.exists() else None


def validate_submission_csv(submission: Path) -> dict[str, Any]:
    if not submission.exists():
        raise FileNotFoundError(submission)
    df = pd.read_csv(submission)
    if df.shape[1] != 1:
        raise ValueError(f"Expected one-column submission, got {df.shape[1]} columns: {df.columns.tolist()}")
    values = pd.to_numeric(df.iloc[:, 0], errors="coerce")
    if values.isna().any():
        raise ValueError(f"Submission contains NaN/non-numeric values: {int(values.isna().sum())}")
    return {
        "submission_rows": int(len(df)),
        "submission_col": str(df.columns[0]),
        "prediction_min": float(values.min()),
        "prediction_max": float(values.max()),
        "prediction_mean": float(values.mean()),
    }


def validate_row_order(exp_dir: Path, sister_stack_dir: Path) -> dict[str, Any]:
    valid_pred_path = exp_dir / "valid_predictions_full.csv"
    ref_path = sister_stack_dir / "base_predictions" / "competition_openmeteo" / "valid.csv"
    if not valid_pred_path.exists():
        return {"row_order_check": "skipped_no_valid_predictions_full_csv"}
    if not ref_path.exists():
        return {"row_order_check": "skipped_no_reference_valid_csv", "reference_path": str(ref_path)}
    valid_pred = pd.read_csv(valid_pred_path)
    ref = pd.read_csv(ref_path)
    if TIME_COL not in valid_pred.columns or TIME_COL not in ref.columns:
        return {"row_order_check": "skipped_missing_time_column"}
    left = pd.to_datetime(valid_pred[TIME_COL]).reset_index(drop=True)
    right = pd.to_datetime(ref[TIME_COL]).reset_index(drop=True)
    equals_ref = left.equals(right)
    return {
        "row_order_check": "ok" if equals_ref else "mismatch",
        "equals_reference_valid_order": bool(equals_ref),
        "is_monotonic_decreasing": bool(left.is_monotonic_decreasing),
        "is_monotonic_increasing": bool(left.is_monotonic_increasing),
        "first_timestamp": str(left.iloc[0]) if len(left) else None,
        "last_timestamp": str(left.iloc[-1]) if len(left) else None,
        "reference_first_timestamp": str(right.iloc[0]) if len(right) else None,
        "reference_last_timestamp": str(right.iloc[-1]) if len(right) else None,
        "rows": int(len(left)),
        "reference_rows": int(len(right)),
    }


def iter_score_candidates(obj: Any, path: str = ""):
    if isinstance(obj, dict):
        for key, value in obj.items():
            next_path = f"{path}.{key}" if path else str(key)
            if isinstance(value, (dict, list)):
                yield from iter_score_candidates(value, next_path)
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                if SCORE_KEY_RE.search(str(key)) or SCORE_KEY_RE.search(next_path):
                    yield next_path, float(value)
            elif isinstance(value, str):
                if SCORE_KEY_RE.search(str(key)) or SCORE_KEY_RE.search(next_path):
                    try:
                        yield next_path, float(value.strip())
                    except Exception:
                        pass
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            yield from iter_score_candidates(value, f"{path}[{i}]")


def normalize_answers(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]
    if isinstance(payload, dict):
        answers = payload.get("answers")
        if isinstance(answers, list):
            return [x for x in answers if isinstance(x, dict)]
    return []


def latest_answer_id(payload: Any) -> int:
    answers = normalize_answers(payload)
    if not answers:
        raise ValueError(f"Cannot find answers list in response: {payload}")
    ids = [int(a["id"]) for a in answers if "id" in a]
    if not ids:
        raise ValueError(f"Cannot find answer id in response: {payload}")
    return max(ids)


def find_answer(payload: Any, answer_id: int) -> dict[str, Any] | None:
    for answer in normalize_answers(payload):
        if int(answer.get("id", -1)) == int(answer_id):
            return answer
    return None


def extract_score_from_answer(answer: dict[str, Any]) -> tuple[float, str]:
    status = answer.get("status_check")
    metrics = answer.get("metrics")
    if status != "APPROVED" or not isinstance(metrics, dict):
        raise ValueError(f"Answer id={answer.get('id')} is not scored yet: status={status}, metrics={metrics}")
    primary = metrics.get("primary")
    all_metrics = metrics.get("all")
    if not isinstance(primary, dict) or "value" not in primary:
        raise ValueError(f"Answer id={answer.get('id')} has no metrics.primary.value: {metrics}")
    score = float(primary["value"])
    metric_name = str(primary.get("name", "primary.value"))
    if isinstance(all_metrics, dict) and metric_name in all_metrics:
        all_score = float(all_metrics[metric_name])
        if abs(all_score - score) > 1e-12:
            raise ValueError(
                f"Primary score mismatch for answer id={answer.get('id')}: "
                f"primary={score}, all[{metric_name}]={all_score}"
            )
        return score, f"answer[{answer.get('id')}].metrics.primary.value == metrics.all.{metric_name}"
    return score, f"answer[{answer.get('id')}].metrics.primary.value"


def get_answers(url: str, access_token: str, timeout: int) -> requests.Response:
    return requests.get(url, cookies={"access_token": access_token}, timeout=timeout)


def wait_for_answer_score(
    url: str,
    access_token: str,
    answer_id: int,
    timeout: int,
    poll_seconds: int,
    poll_interval: int,
) -> tuple[float, str, dict[str, Any], Any]:
    deadline = time.time() + poll_seconds
    last_payload = None
    while True:
        response = get_answers(url, access_token, timeout)
        response.raise_for_status()
        payload = response.json()
        last_payload = payload
        answer = find_answer(payload, answer_id)
        if answer is None:
            raise ValueError(f"Submitted answer id={answer_id} not found in GET response.")
        try:
            score, score_key = extract_score_from_answer(answer)
            return score, score_key, answer, payload
        except ValueError:
            if time.time() >= deadline:
                raise
            time.sleep(poll_interval)


def extract_score(response_text: str, score_key: str | None = None) -> tuple[float, str, Any]:
    try:
        payload = json.loads(response_text)
    except Exception as exc:
        raise ValueError(f"Response is not JSON; cannot safely extract score. Error: {exc}") from exc

    if score_key:
        cur = payload
        for part in score_key.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                raise KeyError(f"score_key={score_key!r} not found in response")
        return float(cur), score_key, payload

    candidates = list(iter_score_candidates(payload))
    dedup: dict[str, float] = {}
    for key, value in candidates:
        # Filter obvious non-score values while still allowing our 7.x leaderboard scores.
        if -1000.0 < value < 1000.0:
            dedup[key] = value

    if len(dedup) == 1:
        key, value = next(iter(dedup.items()))
        return value, key, payload

    if not dedup:
        raise ValueError(f"No score-like numeric fields found in response JSON: {payload}")

    raise ValueError(
        "Multiple score-like fields found; pass --score_key explicitly. "
        + json.dumps(dedup, ensure_ascii=False, indent=2)
    )


def save_response(exp_dir: Path, record: dict[str, Any]) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = exp_dir / f"submit_response_{stamp}.json"
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return path


def update_score_tables(exp_dir: Path, record: dict[str, Any]) -> None:
    score_log = exp_dir / "leaderboard_scores.csv"
    row = {
        "timestamp": record["timestamp"],
        "experiment_id": record["experiment_id"],
        "score": record.get("score"),
        "score_key": record.get("score_key"),
        "status_code": record.get("status_code"),
        "submission_path": record.get("submission_path"),
        "response_path": record.get("response_path"),
    }
    exists = score_log.exists()
    with score_log.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)

    summary = exp_dir.parent / "summary.csv"
    if summary.exists() and record.get("score") is not None:
        df = pd.read_csv(summary)
        if "experiment_id" in df.columns:
            if "leaderboard_score_pct" not in df.columns:
                df["leaderboard_score_pct"] = ""
            mask = df["experiment_id"] == record["experiment_id"]
            if mask.any():
                df.loc[mask, "leaderboard_score_pct"] = record["score"]
            else:
                new_row = {c: "" for c in df.columns}
                new_row["experiment_id"] = record["experiment_id"]
                if "submission_path" in new_row:
                    new_row["submission_path"] = record.get("submission_path", "")
                if "candidate_status" in new_row:
                    new_row["candidate_status"] = "submitted_external"
                new_row["leaderboard_score_pct"] = record["score"]
                df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
            df.to_csv(summary, index=False)


def submit_file(url: str, access_token: str, submission: Path, timeout: int) -> requests.Response:
    with submission.open("rb") as f:
        files = {"file": (submission.name, f, "text/csv")}
        cookies = {"access_token": access_token}
        return requests.post(url, files=files, cookies=cookies, timeout=timeout)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment_dir")
    parser.add_argument("--submission")
    parser.add_argument("--submit_py")
    parser.add_argument("--sister_stack_dir", default=DEFAULT_SISTER_STACK_DIR)
    parser.add_argument("--url")
    parser.add_argument("--access_token")
    parser.add_argument("--score_key", help="Explicit dot-path to score field if response has multiple score-like values.")
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--poll_seconds", type=int, default=180)
    parser.add_argument("--poll_interval", type=int, default=5)
    parser.add_argument("--fetch_answer_id", type=int, help="Do not submit; fetch and record score for an existing answer id.")
    parser.add_argument("--allow_order_mismatch", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    exp_dir, submission, submit_py = resolve_paths(args)
    url_from_file, token_from_file = read_submit_py_config(submit_py) if submit_py else (None, None)
    url = args.url or os.environ.get("HACKATHON_SUBMIT_URL") or url_from_file or DEFAULT_URL
    access_token = args.access_token or os.environ.get("HACKATHON_ACCESS_TOKEN") or token_from_file
    if not access_token:
        raise SystemExit("No access token. Pass --access_token, set HACKATHON_ACCESS_TOKEN, or provide submit.py.")

    experiment_id = exp_dir.name
    submission_info = validate_submission_csv(submission)
    order_info = validate_row_order(exp_dir, Path(args.sister_stack_dir))
    if order_info.get("row_order_check") == "mismatch" and not args.allow_order_mismatch:
        raise SystemExit(
            "Row-order check failed. Refusing to submit. "
            + json.dumps(order_info, ensure_ascii=False, indent=2)
        )

    print(f"Experiment: {experiment_id}")
    print(f"Submission: {submission}")
    print(f"URL: {url}")
    print("Row order:", json.dumps(order_info, ensure_ascii=False))
    print("Submission stats:", json.dumps(submission_info, ensure_ascii=False))

    if args.dry_run:
        print("Dry run: submission not sent.")
        return

    if args.fetch_answer_id:
        answer_id = int(args.fetch_answer_id)
        score, score_key, answer, payload = wait_for_answer_score(
            url, access_token, answer_id, args.timeout, args.poll_seconds, args.poll_interval
        )
        status_code = 200
        print(f"Fetched answer_id: {answer_id}")
    else:
        response = submit_file(url, access_token, submission, args.timeout)
        print("Status:", response.status_code)
        print("Response:", response.text)
        response.raise_for_status()
        post_payload = response.json()
        answer_id = latest_answer_id(post_payload)
        print(f"Submitted answer_id: {answer_id}")
        score, score_key, answer, payload = wait_for_answer_score(
            url, access_token, answer_id, args.timeout, args.poll_seconds, args.poll_interval
        )
        status_code = response.status_code

    print(f"Parsed score: {score} (key: {score_key})")
    print(
        "Scored answer:",
        json.dumps(
            {
                "id": answer.get("id"),
                "submitted_at": answer.get("submitted_at"),
                "status_check": answer.get("status_check"),
                "metrics": answer.get("metrics"),
            },
            ensure_ascii=False,
        ),
    )

    record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "experiment_id": experiment_id,
        "submission_path": str(submission),
        "answer_id": answer_id,
        "status_code": status_code,
        "score": score,
        "score_key": score_key,
        "answer_json": answer,
        "response_json": payload,
        "row_order": order_info,
        "submission_info": submission_info,
    }
    response_path = save_response(exp_dir, record)
    record["response_path"] = str(response_path)
    response_path.write_text(json.dumps(record, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    update_score_tables(exp_dir, record)
    print(f"Saved response: {response_path}")


if __name__ == "__main__":
    main()
