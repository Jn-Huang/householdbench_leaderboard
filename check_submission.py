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
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

from household_bench_eval.parsing import extract_json_value, parse_response
from household_bench_eval.tasks import get_task_spec

ROOT = Path(__file__).resolve().parent
CHECKSUMS = ROOT / "prompt_checksums.csv"
Key = tuple[str, str]


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                row = None
            if not isinstance(row, dict) or "id" not in row or "time" not in row:
                raise ValueError(f"line {number} is not a JSON object with `id` and `time`")
            rows.append(row)
    return rows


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
        try:
            rows = read_jsonl(path)
        except ValueError as error:
            problems.append(f"{task}: prompt file, {error}")
            continue
        if len(rows) != int(expected["rows"]):
            problems.append(f"{task}: {len(rows)} prompts, expected {expected['rows']}")
        elif prompt_checksum(rows) != expected["sha256"]:
            problems.append(f"{task}: the prompts differ from the benchmark's")
        else:
            keys[task] = [row_key(row) for row in rows]
    return keys, problems


def final_answer(task: str, prediction: object) -> str:
    """The answer the scorer would read, or an empty string if it can't read one."""
    try:
        if parse_response(prediction, get_task_spec(task)).ok:
            return json.dumps(extract_json_value(prediction))
    except (OverflowError, RecursionError):  # a runaway number or thousands of brackets
        pass
    return ""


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
    unnamed = sum("prediction" not in row for row in rows)
    if unnamed:
        problems.append(f"{task}: {unnamed} rows without a `prediction` field")
    if problems:
        return [], problems
    by_key = {row_key(row): row for row in rows}
    return [
        {"id": key[0], "time": key[1], "prediction": final_answer(task, by_key[key]["prediction"])}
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
    if args.name and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.name):
        parser.error("--name is one folder name: letters, digits, dots, hyphens and underscores")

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
            try:
                rows = read_jsonl(path)
            except ValueError as error:
                problems.append(f"{task}: prediction file, {error}")
                continue
            cleaned[task], task_problems = clean_predictions(task, rows, task_keys)
            problems += task_problems

    if problems:
        print("\n".join(["Problems to fix:", *(f"  {problem}" for problem in problems)]))
        return 1
    if not args.predictions:
        return 0

    folder = ROOT / "submissions" / args.name
    out = folder / "predictions"
    out.mkdir(parents=True, exist_ok=True)
    invalid = 0
    for task, rows in cleaned.items():
        unreadable = sum(not row["prediction"] for row in rows)
        invalid += unreadable
        if unreadable:
            print(f"  {task}: {unreadable} of {len(rows)} answers can't be read")
        with (out / f"{task}.jsonl").open("w", encoding="utf-8") as handle:
            handle.writelines(json.dumps(row) + "\n" for row in rows)
    print(f"Invalid answers: {invalid} of {sum(map(len, cleaned.values()))}.")
    print(f"Wrote {len(cleaned)} files to {out.relative_to(ROOT)}/.")
    settings = folder / "settings.yaml"
    if not settings.exists():
        shutil.copy(ROOT / "submissions" / "_template" / "settings.yaml", settings)
        print(f"Now fill in {settings.relative_to(ROOT)}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
