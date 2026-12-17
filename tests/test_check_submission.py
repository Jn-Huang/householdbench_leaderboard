"""Run with: uv run --no-project --with pytest --with "household-bench-eval @ git+https://github.com/Jn-Huang/householdbench_eval" pytest"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_submission as cs

TASK = "cons_sce_growth"
PROMPTS = [
    {"id": "1", "time": "2020-01-01", "system": "s", "user": "a", "assistant": "[1.0]"},
    {"id": "1", "time": "2020-02-01", "system": "s", "user": "b", "assistant": "[2.0]"},
]


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr(cs, "ROOT", tmp_path)
    expected = {TASK: {"task": TASK, "rows": "2", "sha256": cs.prompt_checksum(PROMPTS)}}
    monkeypatch.setattr(cs, "load_checksums", lambda: expected)
    write(tmp_path / "prompts" / f"{TASK}.jsonl", PROMPTS)
    template = tmp_path / "submissions" / "_template" / "settings.yaml"
    template.parent.mkdir(parents=True)
    template.write_text("name: My Model\n")
    return tmp_path


def run(repo: Path, predictions: list[dict], name: str = "m") -> int:
    write(repo / "preds" / f"{TASK}.jsonl", predictions)
    return cs.main(["--prompts", str(repo / "prompts"), "--predictions", str(repo / "preds"), "--name", name])


def answers(*texts: str) -> list[dict]:
    return [{"id": p["id"], "time": p["time"], "prediction": t} for p, t in zip(PROMPTS, texts, strict=True)]


def test_checksum_ignores_order_and_other_fields_but_not_the_prompt():
    reordered = [{k: v for k, v in row.items() if k != "assistant"} for row in reversed(PROMPTS)]
    assert cs.prompt_checksum(reordered) == cs.prompt_checksum(PROMPTS)
    changed = [PROMPTS[0], {**PROMPTS[1], "user": "b "}]
    assert cs.prompt_checksum(changed) != cs.prompt_checksum(PROMPTS)


def test_submission_keeps_only_id_time_and_final_answer(repo):
    rows = answers("<think>My income was 50,000</think>I expect [3.5]", "[4]")
    rows[0]["usage"] = {"cost": 1}
    assert run(repo, rows) == 0
    out = cs.read_jsonl(repo / "submissions" / "m" / "predictions" / f"{TASK}.jsonl")
    assert out == answers("[3.5]", "[4]")


def test_unreadable_answer_is_written_empty(repo, capsys):
    assert run(repo, answers("My income was 50,000, so I can't say", "[1, 2]")) == 0
    out = cs.read_jsonl(repo / "submissions" / "m" / "predictions" / f"{TASK}.jsonl")
    assert [row["prediction"] for row in out] == ["", ""]
    assert "Invalid answers: 2 of 2." in capsys.readouterr().out


@pytest.mark.parametrize("text", ["[" + "9" * 400 + "]", "[" * 100_000])
def test_runaway_answer_counts_as_invalid(text):
    assert cs.final_answer(TASK, text) == ""


def test_settings_are_created_once_and_then_kept(repo):
    assert run(repo, answers("[1]", "[2]")) == 0
    settings = repo / "submissions" / "m" / "settings.yaml"
    settings.write_text("name: Mine\n")
    assert run(repo, answers("[1]", "[2]")) == 0
    assert settings.read_text() == "name: Mine\n"


@pytest.mark.parametrize("name", ["_template", "../x", "org/model", ""])
def test_name_must_be_one_folder(repo, name):
    with pytest.raises(SystemExit):
        run(repo, answers("[1]", "[2]"), name)


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (answers("[1]", "[2]")[:1], "1 missing rows"),
        (answers("[1]", "[2]") + answers("[1]", "[2]")[:1], "1 repeated rows"),
        ([*answers("[1]", "[2]"), {"id": "9", "time": "2020-01-01", "prediction": "[1]"}], "1 unknown rows"),
        ([{"id": p["id"], "time": p["time"], "response": "[1]"} for p in PROMPTS], "2 rows without a `prediction`"),
        ([{"id": "1", "prediction": "[1]"}], "prediction file, line 1 is not a JSON object"),
    ],
)
def test_wrong_rows_stop_the_submission(repo, capsys, rows, message):
    assert run(repo, rows) == 1
    assert message in capsys.readouterr().out
    assert not (repo / "submissions" / "m").exists()


def test_changed_prompts_stop_the_submission(repo, capsys):
    write(repo / "prompts" / f"{TASK}.jsonl", [PROMPTS[0], {**PROMPTS[1], "user": "c"}])
    assert run(repo, answers("[1]", "[2]")) == 1
    assert "the prompts differ" in capsys.readouterr().out


def test_published_checksums_cover_the_benchmark():
    checksums = cs.load_checksums()
    assert len(checksums) == 32
    assert sum(int(row["rows"]) for row in checksums.values()) == 6079
    for task in checksums:
        cs.get_task_spec(task)
