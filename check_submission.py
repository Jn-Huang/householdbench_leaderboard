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

A survey provider can revise its data after the benchmark was built, so a rebuilt task can
lose a test row or change a few. In the 15 rebuilt tasks up to 5% of the rows may differ or be
missing; the check names the rows that differ. Rows that differ are scored as usual, and missing
rows count as invalid answers. The 17 downloaded tasks must match exactly. The check compares
checksums over groups of at least 10 rows, never over one row, so the published checksums can't
be used to recover survey answers.
"""

from __future__ import annotations

import argparse
import csv
import functools
import hashlib
import json
import math
import re
import shutil
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from household_bench_eval.parsing import extract_json_value, parse_response
from household_bench_eval.tasks import get_task_spec

ROOT = Path(__file__).resolve().parent
CHECKSUMS = ROOT / "prompt_checksums.csv"
TEST_ROWS = ROOT / "test_rows.csv"
GROUP_CHECKSUMS = ROOT / "prompt_groups.csv"
PROMPT_CHECK = "prompt_check.csv"
# Share of a task's test rows that may differ or be missing after a provider revision.
MAX_CHANGED_SHARE = 0.05
GROUP = 10  # rows per checksum group
PARTITIONS = 8  # ways of dividing a task's test rows into groups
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


def prompt_records(rows: list[dict]) -> list[bytes]:
    """What a model sees, one line per row, sorted by id and time."""
    return [
        json.dumps([*row_key(row), row["system"], row["user"]], ensure_ascii=True).encode() + b"\n"
        for row in sorted(rows, key=row_key)
    ]


def prompt_checksum(rows: list[dict]) -> str:
    """SHA-256 of what a model sees, whatever the row order or the extra fields."""
    digest = hashlib.sha256()
    for record in prompt_records(rows):
        digest.update(record)
    return digest.hexdigest()


def receipt(name: str, task: str, rows: list[dict]) -> str:
    """SHA-256 of the submission's name followed by the matching prompts. Only someone with the
    prompts can compute it, and it differs between submissions, so it can't be copied."""
    digest = hashlib.sha256(json.dumps(["householdbench prompt receipt", name, task]).encode() + b"\n")
    for record in prompt_records(rows):
        digest.update(record)
    return digest.hexdigest()


def row_hash(task: str, key: Key) -> str:
    """The key under which test_rows.csv lists a row, so that it names no survey identifier."""
    return hashlib.sha256(f"{task}\t{key[0]}\t{key[1]}".encode()).hexdigest()[:16]


@functools.cache
def row_groups(task: str, rows: int) -> dict[int, tuple[str, ...]]:
    """The checksum groups of each test row, by its position in the sample.

    Each of the 8 partitions orders the positions by a hash and cuts them into groups of at
    least 10 rows (a task with fewer rows has one group). A row whose groups all differ almost
    always differs itself.
    """
    out: dict[int, list[str]] = {position: [] for position in range(1, rows + 1)}
    count = max(1, rows // GROUP)
    for partition in range(1, PARTITIONS + 1):
        order = sorted(out, key=lambda p: hashlib.sha256(f"{task}\t{partition}\t{p}".encode()).digest())
        size, larger = divmod(rows, count)
        start = 0
        for group in range(count):
            end = start + size + (group < larger)
            for position in order[start:end]:
                out[position].append(f"{partition}.{group + 1}")
            start = end
    return {position: tuple(names) for position, names in out.items()}


def allowed_changes(rows: int, source: str) -> int:
    """Rows that may differ or be missing. Downloaded tasks can't be revised, so none there."""
    return math.floor(rows * MAX_CHANGED_SHARE) if source == "rebuild" else 0


def load_checksums(path: Path = CHECKSUMS) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return {row["task"]: row for row in csv.DictReader(handle)}


def load_test_rows(path: Path = TEST_ROWS) -> dict[str, dict[str, int]]:
    """Each task's test rows: row hash to position in the benchmark's sample."""
    rows: dict[str, dict[str, int]] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            rows.setdefault(row["task_id"], {})[row["row_key"]] = int(row["split_position"])
    return rows


def load_group_checksums(path: Path = GROUP_CHECKSUMS) -> dict[str, dict[str, str]]:
    groups: dict[str, dict[str, str]] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            groups.setdefault(row["task"], {})[row["group"]] = row["sha256"]
    return groups


@dataclass
class TaskCheck:
    task: str
    expected: int
    source: str
    rows: list[dict] = field(default_factory=list)  # the benchmark's rows in the file, in file order
    differ: list[Key] = field(default_factory=list)  # rows whose prompt may differ
    extra: list[Key] = field(default_factory=list)  # rows that aren't test rows; left out

    @property
    def missing(self) -> int:
        return self.expected - len(self.rows)

    @property
    def changed(self) -> int:
        return len(self.differ) + self.missing

    @property
    def matching_rows(self) -> list[dict]:
        differ = set(self.differ)
        return [row for row in self.rows if row_key(row) not in differ]

    @property
    def allowed(self) -> int:
        return allowed_changes(self.expected, self.source)

    @property
    def accepted(self) -> bool:
        return self.changed <= self.allowed

    def summary(self) -> str:
        parts = [f"{self.task}: {len(self.matching_rows)} of {self.expected} rows match"]
        if self.differ:
            listed = ", ".join(f"{key[0]}@{key[1]}" for key in self.differ)
            parts.append(f"{len(self.differ)} may differ ({listed})")
        if self.missing:
            parts.append(f"{self.missing} missing")
        if self.extra:
            extra = len(self.extra)
            parts.append(f"{extra} {'row' if extra == 1 else 'rows'} not in the test set, left out")
        return "; ".join(parts)


def check_task(task: str, rows: list[dict], expected: dict[str, str], test_rows: dict[str, int],
               groups: dict[str, str]) -> TaskCheck:
    """Find the benchmark's rows in a prompt file and the ones whose prompt differs.

    A row is reported only if all of its groups differ, so one or two changed rows are named
    exactly. More changed rows can, rarely, also name a row that matches.
    """
    check = TaskCheck(task, int(expected["rows"]), expected["source"])
    positions = {}
    for row in rows:
        position = test_rows.get(row_hash(task, row_key(row)))
        if position is None:
            check.extra.append(row_key(row))
        else:
            check.rows.append(row)
            positions[row_key(row)] = position
    if not check.missing and prompt_checksum(check.rows) == expected["sha256"]:
        return check
    members: dict[str, list[dict]] = {}
    for row in check.rows:
        for group in row_groups(task, check.expected)[positions[row_key(row)]]:
            members.setdefault(group, []).append(row)
    failing = {group for group, checksum in groups.items() if prompt_checksum(members.get(group, [])) != checksum}
    check.differ = [
        row_key(row) for row in check.rows if set(row_groups(task, check.expected)[positions[row_key(row)]]) <= failing
    ]
    return check


def check_prompts(prompts_dir: Path, checksums: dict[str, dict[str, str]]) -> tuple[dict[str, TaskCheck], list[str]]:
    """Return the check of each task whose file could be read, and one message per problem."""
    test_rows, groups = load_test_rows(), load_group_checksums()
    checks: dict[str, TaskCheck] = {}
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
        repeated = sum(count > 1 for count in Counter(map(row_key, rows)).values())
        if repeated:
            problems.append(f"{task}: {repeated} repeated rows in the prompt file")
            continue
        incomplete = sum(not isinstance(row.get(field), str) for row in rows for field in ("system", "user"))
        if incomplete:
            problems.append(f"{task}: {incomplete} rows without a `system` or `user` text")
            continue
        check = check_task(task, rows, expected, test_rows[task], groups[task])
        checks[task] = check
        if not check.accepted:
            problems.append(f"{check.summary()}. At most {check.allowed} may differ or be missing")
    return checks, problems


def final_answer(task: str, prediction: object) -> str:
    """The answer the scorer would read, or an empty string if it can't read one."""
    try:
        if parse_response(prediction, get_task_spec(task)).ok:
            return json.dumps(extract_json_value(prediction))
    except (OverflowError, RecursionError):  # a runaway number or thousands of brackets
        pass
    return ""


def clean_predictions(task: str, rows: list[dict], keys: list[Key], ignore: list[Key] = ()) -> tuple[list[dict], list[str]]:
    """Keep id, time and final answer, in prompt order, and report missing or odd rows.

    Rows in `ignore` (prompt rows that aren't test rows) are dropped without a complaint.
    """
    ignored = set(ignore)
    rows = [row for row in rows if row_key(row) not in ignored]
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


def write_prompt_check(path: Path, name: str, checks: dict[str, TaskCheck]) -> None:
    """One row per task: rows that differ or are missing, and the receipt of the rest."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["task", "rows", "missing", "may_differ", "receipt"])
        for task, check in checks.items():
            differ = " ".join(f"{key[0]}@{key[1]}" for key in check.differ)
            writer.writerow([task, check.expected, check.missing, differ, receipt(name, task, check.matching_rows)])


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
    checks, problems = check_prompts(args.prompts, checksums)
    exact = sum(check.changed == 0 for check in checks.values())
    close = sum(0 < check.changed and check.accepted for check in checks.values())
    print(f"Prompts: {exact} of {len(checksums)} tasks match the benchmark.")
    if close:
        print(f"{close} more match except a few rows, which is allowed:")
    for check in checks.values():
        if check.accepted and (check.changed or check.extra):
            print(f"  {check.summary()}")

    cleaned: dict[str, list[dict]] = {}
    if args.predictions:
        for task, check in checks.items():
            if not check.accepted:
                continue
            path = args.predictions / f"{task}.jsonl"
            if not path.is_file():
                problems.append(f"{task}: no prediction file")
                continue
            try:
                rows = read_jsonl(path)
            except ValueError as error:
                problems.append(f"{task}: prediction file, {error}")
                continue
            keys = [row_key(row) for row in check.rows]
            cleaned[task], task_problems = clean_predictions(task, rows, keys, check.extra)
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
    write_prompt_check(folder / PROMPT_CHECK, args.name, checks)
    print(f"Invalid answers: {invalid} of {sum(map(len, cleaned.values()))}.")
    print(f"Wrote {len(cleaned)} files to {out.relative_to(ROOT)}/ and {PROMPT_CHECK}.")
    settings = folder / "settings.yaml"
    if not settings.exists():
        shutil.copy(ROOT / "submissions" / "_template" / "settings.yaml", settings)
        print(f"Now fill in {settings.relative_to(ROOT)}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
