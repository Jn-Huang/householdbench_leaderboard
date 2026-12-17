# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "household-bench-eval @ git+https://github.com/Jn-Huang/householdbench_eval@e7c6ddbb3691108faccccdbd944e8a343ac265e1",
# ]
# ///
"""Check your test prompts and predictions, then write the files for a submission.

    uv run check_submission.py --prompts <dir> --predictions <dir> --name <submission>

--prompts and --predictions each hold one <task>.jsonl per task. Without --predictions,
only the prompts are checked. The submission keeps `id`, `time` and the final answer of
each row. Prompts, reasoning and any text around the answer are left out, because they can
repeat survey data that may not be redistributed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from household_bench_eval.parsing import extract_json_value, parse_response
from household_bench_eval.tasks import get_task_spec

ROOT = Path(__file__).resolve().parent
CHECKSUMS = ROOT / "prompt_checksums.csv"
Key = tuple[str, str]


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def row_key(row: dict) -> Key:
    return str(row["id"]), str(row["time"])


def prompt_checksum(rows: list[dict]) -> str:
    """SHA-256 of what a model sees, whatever the row order or the extra fields."""
    digest = hashlib.sha256()
    for row in sorted(rows, key=row_key):
        record = [*row_key(row), row["system"], row["user"]]
        digest.update(json.dumps(record, ensure_ascii=True).encode() + b"\n")
    return digest.hexdigest()


def load_checksums(path: Path = CHECKSUMS) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return {row["task"]: row for row in csv.DictReader(handle)}


def check_prompts(prompts_dir: Path, checksums: dict[str, dict[str, str]]) -> tuple[dict[str, list[Key]], list[str]]:
    """Return the row keys of each matching task, and one message per problem."""
    keys: dict[str, list[Key]] = {}
    problems: list[str] = []
    for task, expected in checksums.items():
        path = prompts_dir / f"{task}.jsonl"
        if not path.is_file():
            problems.append(f"{task}: no prompt file")
            continue
        rows = read_jsonl(path)
        if len(rows) != int(expected["rows"]):
            problems.append(f"{task}: {len(rows)} prompts, expected {expected['rows']}")
        elif prompt_checksum(rows) != expected["sha256"]:
            problems.append(f"{task}: the prompts differ from the benchmark's")
        else:
            keys[task] = [row_key(row) for row in rows]
    return keys, problems


def final_answer(task: str, prediction: object) -> str:
    """The answer the scorer would read, or an empty string if it can't read one."""
    if not parse_response(prediction, get_task_spec(task)).ok:
        return ""
    return json.dumps(extract_json_value(prediction))


def clean_predictions(task: str, rows: list[dict], keys: list[Key]) -> tuple[list[dict], list[str]]:
    """Keep id, time and final answer, in prompt order, and report missing or odd rows."""
    counts = Counter(row_key(row) for row in rows)
    expected = set(keys)
    problems = []
    for label, number in (
        ("missing", len(expected - counts.keys())),
        ("unknown", len(counts.keys() - expected)),
        ("repeated", sum(count > 1 for count in counts.values())),
    ):
        if number:
            problems.append(f"{task}: {number} {label} rows")
    if problems:
        return [], problems
    by_key = {row_key(row): row for row in rows}
    return [
        {"id": key[0], "time": key[1], "prediction": final_answer(task, by_key[key].get("prediction"))}
        for key in keys
    ], []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompts", type=Path, required=True, help="folder with one prompt file per task")
    parser.add_argument("--predictions", type=Path, help="folder with one prediction file per task")
    parser.add_argument("--name", help="folder name of your submission under submissions/")
    args = parser.parse_args(argv)
    if bool(args.predictions) != bool(args.name):
        parser.error("--predictions and --name go together")

    checksums = load_checksums()
    keys, problems = check_prompts(args.prompts, checksums)
    print(f"Prompts: {len(keys)} of {len(checksums)} tasks match the benchmark.")

    cleaned: dict[str, list[dict]] = {}
    if args.predictions:
        for task, task_keys in keys.items():
            path = args.predictions / f"{task}.jsonl"
            if not path.is_file():
                problems.append(f"{task}: no prediction file")
                continue
            cleaned[task], task_problems = clean_predictions(task, read_jsonl(path), task_keys)
            problems += task_problems

    if problems:
        print("\n".join(["Problems to fix:", *(f"  {problem}" for problem in problems)]))
        return 1
    if not args.predictions:
        return 0

    out = ROOT / "submissions" / args.name / "predictions"
    out.mkdir(parents=True, exist_ok=True)
    for task, rows in cleaned.items():
        unreadable = sum(not row["prediction"] for row in rows)
        if unreadable:
            print(f"  {task}: {unreadable} answers can't be read and count as invalid")
        with (out / f"{task}.jsonl").open("w", encoding="utf-8") as handle:
            handle.writelines(json.dumps(row) + "\n" for row in rows)
    print(f"Wrote {len(cleaned)} files to {out.relative_to(ROOT)}/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
