"""Run with the same command as test_check_submission.py."""

import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_check_submission import TASK, many, publish, revised, write

import check_pull_request as pr
import check_submission as cs


@pytest.fixture
def submission(tmp_path, monkeypatch):
    """A submission written by check_submission.py from prompts with one changed row."""
    monkeypatch.setattr(cs, "ROOT", tmp_path)
    (tmp_path / "submissions" / "_template").mkdir(parents=True)
    (tmp_path / "submissions" / "_template" / "settings.yaml").write_text(
        "name: My Model\nrun_by: self\ntraining_data: none\n"
    )
    rows = many(40)
    publish(monkeypatch, rows)
    write(tmp_path / "gold" / f"{TASK}.jsonl", rows)
    prompts = revised(rows, changed=[7])
    write(tmp_path / "prompts" / f"{TASK}.jsonl", prompts)
    write(tmp_path / "preds" / f"{TASK}.jsonl",
          [{"id": row["id"], "time": row["time"], "prediction": "I think [2.5]"} for row in prompts])
    assert cs.main(["--prompts", str(tmp_path / "prompts"), "--predictions", str(tmp_path / "preds"),
                    "--name", "m"]) == 0
    return tmp_path / "submissions" / "m"


def test_a_written_submission_passes(submission):
    assert pr.check_folder(submission) == []
    assert pr.check_folder(submission, submission.parents[1] / "gold") == []


def edit_prompt_check(folder: Path, **values: str) -> None:
    path = folder / cs.PROMPT_CHECK
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    rows[0].update(values)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def test_a_copied_receipt_fails(submission):
    other = cs.receipt("someone-else", TASK, [])
    edit_prompt_check(submission, receipt=other)
    assert pr.check_folder(submission) == []  # without the prompts only its form is checked
    assert "the receipt doesn't match" in pr.check_folder(submission, submission.parents[1] / "gold")[0]


def test_hiding_a_changed_row_fails_the_receipt(submission):
    edit_prompt_check(submission, may_differ="")
    assert "the receipt doesn't match" in pr.check_folder(submission, submission.parents[1] / "gold")[0]


def test_too_many_changed_rows_fail(submission):
    edit_prompt_check(submission, may_differ=" ".join(f"{i}@2020-01-01" for i in range(3)))
    assert "3 rows differ or are missing; at most 2 may" in pr.check_folder(submission)[0]


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ({"id": "0", "time": "2020-01-01", "prediction": "[1]", "reasoning": "x"}, "only id, time and a prediction"),
        ({"id": "0", "time": "2020-01-01", "prediction": "My income is 50,000 [1]"}, "keeps only the answer"),
        ({"id": "x", "time": "2020-01-01", "prediction": "[1]"}, "aren't test rows"),
    ],
)
def test_rows_must_be_clean_test_rows(submission, row, message):
    path = submission / "predictions" / f"{TASK}.jsonl"
    rows = cs.read_jsonl(path)
    rows[0] = row
    write(path, rows)
    assert any(message in problem for problem in pr.check_folder(submission))


def test_other_files_fail(submission):
    (submission / "prompts.jsonl").write_text(json.dumps({"user": "survey text"}))
    assert pr.check_folder(submission) == ["m: unexpected file prompts.jsonl"]


def test_a_malformed_prompt_check_fails(submission):
    path = submission / cs.PROMPT_CHECK
    path.write_text(path.read_text().splitlines()[0] + "\n" + f"{TASK},40\n")
    assert "must have the columns" in pr.check_folder(submission)[0]


def test_symbolic_links_fail(submission):
    (submission / "predictions" / f"{TASK}.jsonl").unlink()
    (submission / "predictions" / f"{TASK}.jsonl").symlink_to(submission / "settings.yaml")
    assert "symbolic links aren't allowed" in pr.check_folder(submission)[0]


def test_quoted_settings_are_read(submission):
    settings = submission / "settings.yaml"
    settings.write_text(settings.read_text().replace("run_by: self", 'run_by: "self"'))
    assert pr.check_folder(submission) == []


def test_a_removed_submission_fails(submission, capsys):
    assert pr.main([str(submission.parent / "gone")]) == 1
    assert "removes this submission" in capsys.readouterr().out


def test_we_run_it_needs_only_settings(submission):
    folder = submission.parent / "n"
    folder.mkdir()
    (folder / "settings.yaml").write_text("name: N\nrun_by: householdbench\ntraining_data: none\n")
    assert pr.check_folder(folder) == []
    (folder / "predictions.jsonl").write_text("")
    assert pr.check_folder(folder) == ["n: unexpected file predictions.jsonl"]
