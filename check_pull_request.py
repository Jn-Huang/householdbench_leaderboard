# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "household-bench-eval @ git+https://github.com/Jn-Huang/householdbench_eval@e7c6ddbb3691108faccccdbd944e8a343ac265e1",
# ]
# ///
"""Check submission folders in a pull request. For maintainers and the pull-request workflow.

    uv run check_pull_request.py submissions/<name> [...]
    uv run check_pull_request.py --changed-since origin/main [--pull-request <checkout>]
    uv run check_pull_request.py submissions/<name> --prompts <dir>

Without --prompts it needs no survey data: it checks the files, the rows and the answers, and
that at most 5% of each rebuilt task's rows differ or are missing (none in a downloaded task).
With --prompts, a folder with the benchmark's own test prompts, it also recomputes each task's
receipt, which shows that the submitter checked the right prompts. Run that before merging.

The workflow runs this script and its checksum files from the base branch, and reads only the
submission folders from the pull request's checkout (--pull-request); it runs nothing from the
pull request.
"""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path

import check_submission as cs

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
RUN_BY = ("self", "householdbench")
REQUIRED_SETTINGS = ("name", "run_by", "training_data")


PROMPT_CHECK_COLUMNS = ["task", "rows", "missing", "may_differ", "receipt"]


def read_settings(path: Path) -> dict[str, str]:
    """Top-level `key: value` pairs of settings.yaml; nested settings are not needed here."""
    settings = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"([A-Za-z_]+):\s*(.*?)\s*(?:#.*)?$", line)
        if match:
            value = match[2]
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
                value = value[1:-1]
            settings[match[1]] = value
    return settings


def check_folder(folder: Path, gold: Path | None = None) -> list[str]:
    """Return one message per problem in one submission folder."""
    name = folder.name
    if folder.parent.name != "submissions" or not NAME.fullmatch(name):
        return [f"{folder}: submissions go in submissions/<name>/, with letters, digits, dots, hyphens and underscores"]
    settings_path = folder / "settings.yaml"
    if not settings_path.is_file():
        return [f"{name}: no settings.yaml"]
    settings = read_settings(settings_path)
    problems = [f"{name}: settings.yaml has no {key}" for key in REQUIRED_SETTINGS if not settings.get(key)]
    run_by = settings.get("run_by")
    if run_by not in RUN_BY:
        return [*problems, f"{name}: run_by is {run_by!r}, not self or householdbench"]
    links = [path for path in [folder, *folder.rglob("*")] if path.is_symlink()]
    if links:
        return [f"{name}: symbolic links aren't allowed ({links[0].relative_to(folder.parent)})"]
    files = sorted(path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file())
    if run_by == "householdbench":
        return problems + [f"{name}: unexpected file {path}" for path in files if path != "settings.yaml"]

    checksums = cs.load_checksums()
    expected_files = {"settings.yaml", cs.PROMPT_CHECK, *(f"predictions/{task}.jsonl" for task in checksums)}
    problems += [f"{name}: unexpected file {path}" for path in files if path not in expected_files]
    problems += [f"{name}: no {path}" for path in sorted(expected_files - set(files))]
    if problems:
        return problems

    with (folder / cs.PROMPT_CHECK).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        entries = list(reader)
    prompt_check = {row["task"]: row for row in entries}
    if (reader.fieldnames != PROMPT_CHECK_COLUMNS or len(prompt_check) != len(entries)
            or set(prompt_check) != set(checksums)
            or any(None in row.values() or None in row for row in entries)):
        columns = ", ".join(PROMPT_CHECK_COLUMNS)
        return [f"{name}: {cs.PROMPT_CHECK} must have the columns {columns} and one row per task; write it with check_submission.py"]
    test_rows = cs.load_test_rows()
    gold_checks = cs.check_prompts(gold, checksums)[0] if gold else {}
    for task, expected in checksums.items():
        entry = prompt_check[task]
        try:
            rows = cs.read_jsonl(folder / "predictions" / f"{task}.jsonl")
            missing = int(entry["missing"])
        except ValueError as error:
            problems.append(f"{name}/{task}: {error}")
            continue
        differ = set(entry["may_differ"].split())
        keys = [cs.row_key(row) for row in rows]
        if len(set(keys)) != len(keys):
            problems.append(f"{name}/{task}: repeated rows")
        unknown = [key for key in keys if cs.row_hash(task, key) not in test_rows[task]]
        if unknown:
            problems.append(f"{name}/{task}: {len(unknown)} rows aren't test rows")
        if len(keys) + missing != int(expected["rows"]):
            problems.append(f"{name}/{task}: {len(keys)} rows and {missing} missing, expected {expected['rows']}")
        if not differ <= {f"{key[0]}@{key[1]}" for key in keys}:
            problems.append(f"{name}/{task}: may_differ lists rows that aren't in the predictions")
        allowed = cs.allowed_changes(int(expected["rows"]), expected["source"])
        if missing < 0 or len(differ) + missing > allowed:
            problems.append(f"{name}/{task}: {len(differ) + missing} rows differ or are missing; at most {allowed} may")
        for row in rows:
            if set(row) != {"id", "time", "prediction"} or not isinstance(row["prediction"], str):
                problems.append(f"{name}/{task}: rows must hold only id, time and a prediction string")
                break
            if row["prediction"] and cs.final_answer(task, row["prediction"]) != row["prediction"]:
                problems.append(f"{name}/{task}: write the files with check_submission.py, which keeps only the answer")
                break
        if not re.fullmatch(r"[0-9a-f]{64}", entry["receipt"]):
            problems.append(f"{name}/{task}: the receipt is not a SHA-256")
        elif gold:
            matching = [row for row in gold_checks[task].rows
                        if cs.row_key(row) in set(keys) and f"{cs.row_key(row)[0]}@{cs.row_key(row)[1]}" not in differ]
            if cs.receipt(name, task, matching) != entry["receipt"]:
                problems.append(f"{name}/{task}: the receipt doesn't match the benchmark's prompts")
    return problems


def changed_folders(base: str, checkout: Path) -> tuple[list[Path], list[str]]:
    """Submission folders a pull request touches, and the files it changes outside them.

    A folder the pull request removes is returned too; checking it reports the removal."""
    output = subprocess.run(["git", "diff", "--name-only", "--no-renames", "-z", f"{base}...HEAD"],
                            cwd=checkout, check=True, capture_output=True, text=True).stdout
    paths = [path for path in output.split("\0") if path]
    folders, outside = set(), []
    for path in paths:
        parts = path.split("/")
        if len(parts) >= 3 and parts[0] == "submissions" and parts[1] != "_template":
            folders.add(checkout / "submissions" / parts[1])
        else:
            outside.append(path)
    return sorted(folders), outside


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="*", type=Path, help="submission folders to check")
    parser.add_argument("--changed-since", metavar="REF", help="check the folders changed since this git ref")
    parser.add_argument("--pull-request", type=Path, default=cs.ROOT, metavar="DIR",
                        help="checkout of the pull request, for --changed-since (default: this repository)")
    parser.add_argument("--prompts", type=Path, help="the benchmark's test prompts, to recompute the receipts")
    args = parser.parse_args(argv)
    folders, problems = list(args.folders), []
    if args.changed_since:
        changed, outside = changed_folders(args.changed_since, args.pull_request.resolve())
        folders += changed
        problems += [f"only add files under submissions/<name>/, not {path}" for path in outside]
    if not folders and not problems:
        parser.error("give submission folders or --changed-since")
    for folder in folders:
        if folder.is_dir() and not folder.is_symlink():
            problems += check_folder(folder, args.prompts)
        else:
            problems.append(f"{folder.name}: the pull request removes this submission; ask us instead")
    if problems:
        print("\n".join(["Problems:", *(f"  {problem}" for problem in problems)]))
        return 1
    print(f"{len(folders)} submission folders are fine.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
