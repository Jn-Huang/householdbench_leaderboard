"""Run with: uv run --no-project --with pytest --with "household-bench-eval @ git+https://github.com/Jn-Huang/householdbench_eval" pytest"""

import csv
import hashlib
import json
import random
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


def publish(monkeypatch, rows: list[dict], source: str = "rebuild") -> None:
    """Make `rows` the benchmark's test prompts, with their checksums, row list and groups."""
    expected = {TASK: {"task": TASK, "rows": str(len(rows)), "source": source, "sha256": cs.prompt_checksum(rows)}}
    positions = {cs.row_key(row): position for position, row in enumerate(rows, start=1)}
    members: dict[str, list[dict]] = {}
    for row in rows:
        for group in cs.row_groups(TASK, len(rows))[positions[cs.row_key(row)]]:
            members.setdefault(group, []).append(row)
    monkeypatch.setattr(cs, "load_checksums", lambda: expected)
    monkeypatch.setattr(
        cs, "load_test_rows", lambda: {TASK: {cs.row_hash(TASK, key): p for key, p in positions.items()}}
    )
    monkeypatch.setattr(
        cs, "load_group_checksums",
        lambda: {TASK: {group: cs.prompt_checksum(group_rows) for group, group_rows in members.items()}},
    )


def many(n: int) -> list[dict]:
    return [{"id": str(i), "time": "2020-01-01", "system": "s", "user": f"row {i}"} for i in range(n)]


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr(cs, "ROOT", tmp_path)
    publish(monkeypatch, PROMPTS)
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
    out = capsys.readouterr().out
    assert "1@2020-02-01" in out and "At most 0 may differ or be missing" in out


def revised(rows: list[dict], changed: list[int] = (), dropped: list[int] = (), added: int = 0) -> list[dict]:
    """The rows as a provider revision would leave them."""
    out = [{**row, "user": row["user"] + " revised"} if i in changed else row
           for i, row in enumerate(rows) if i not in dropped]
    return out + [{"id": f"new{i}", "time": "2020-01-01", "system": "s", "user": "new"} for i in range(added)]


def test_one_changed_row_is_named_exactly():
    rows = many(200)
    for changed in range(200):
        check = cs.check_task(TASK, revised(rows, [changed]), *published_for(rows))
        assert check.differ == [cs.row_key(rows[changed])]


def published_for(rows: list[dict]) -> tuple[dict, dict, dict]:
    class Patch:
        def setattr(self, target, name, value):
            setattr(self, name, value)
    patch = Patch()
    publish(patch, rows)
    return patch.load_checksums()[TASK], patch.load_test_rows()[TASK], patch.load_group_checksums()[TASK]


@pytest.mark.parametrize("n", [79, 100, 200])
def test_changed_rows_are_always_named_and_rarely_too_many(n):
    rows, rng, extra = many(n), random.Random(0), []
    for _ in range(300):
        changed = rng.sample(range(n), rng.randint(1, cs.allowed_changes(n, "rebuild")))
        check = cs.check_task(TASK, revised(rows, changed), *published_for(rows))
        named = {key for key in check.differ}
        assert {cs.row_key(rows[i]) for i in changed} <= named
        extra.append(len(named) - len(changed))
    assert sum(extra) / len(extra) < 0.1


@pytest.mark.parametrize("n", [1, 9, 11, 15, 41, 79, 100, 200])
def test_every_group_holds_at_least_ten_rows_or_the_whole_task(n):
    sizes = {}
    for names in cs.row_groups(TASK, n).values():
        assert len(names) == cs.PARTITIONS
        for group in names:
            sizes[group] = sizes.get(group, 0) + 1
    assert min(sizes.values()) >= min(n, 10)


def test_a_few_changed_or_missing_rows_are_allowed_and_left_out(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cs, "ROOT", tmp_path)
    (tmp_path / "submissions" / "_template").mkdir(parents=True)
    (tmp_path / "submissions" / "_template" / "settings.yaml").write_text("name: x\n")
    rows = many(200)
    publish(monkeypatch, rows)
    prompts = revised(rows, changed=[5, 150], dropped=[60], added=1)
    write(tmp_path / "prompts" / f"{TASK}.jsonl", prompts)
    write(tmp_path / "preds" / f"{TASK}.jsonl",
          [{"id": row["id"], "time": row["time"], "prediction": "[1.0]"} for row in prompts])
    assert cs.main(["--prompts", str(tmp_path / "prompts"), "--predictions", str(tmp_path / "preds"), "--name", "m"]) == 0
    out = capsys.readouterr().out
    assert "Prompts: 0 of 1 tasks match the benchmark.\n1 more match except a few rows" in out
    assert "197 of 200 rows match; 2 may differ (5@2020-01-01, 150@2020-01-01); 1 missing" in out
    folder = tmp_path / "submissions" / "m"
    written = cs.read_jsonl(folder / "predictions" / f"{TASK}.jsonl")
    assert len(written) == 199 and {"id": "new0", "time": "2020-01-01", "prediction": "[1.0]"} not in written
    with (folder / cs.PROMPT_CHECK).open() as handle:
        (entry,) = csv.DictReader(handle)
    assert entry["missing"] == "1" and entry["may_differ"] == "5@2020-01-01 150@2020-01-01"
    matching = [row for i, row in enumerate(rows) if i not in (5, 60, 150)]
    assert entry["receipt"] == cs.receipt("m", TASK, matching)


def test_too_many_changed_rows_stop_the_submission(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cs, "ROOT", tmp_path)
    rows = many(200)
    publish(monkeypatch, rows)
    write(tmp_path / "prompts" / f"{TASK}.jsonl", revised(rows, changed=list(range(0, 200, 19))))
    assert cs.main(["--prompts", str(tmp_path / "prompts")]) == 1
    assert "At most 10 may differ or be missing" in capsys.readouterr().out


def test_downloaded_tasks_must_match_exactly(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cs, "ROOT", tmp_path)
    rows = many(200)
    publish(monkeypatch, rows, source="Hugging Face")
    write(tmp_path / "prompts" / f"{TASK}.jsonl", revised(rows, changed=[3]))
    assert cs.main(["--prompts", str(tmp_path / "prompts")]) == 1
    assert "At most 0 may differ" in capsys.readouterr().out


def test_a_prompt_without_its_text_is_reported(repo, capsys):
    write(repo / "prompts" / f"{TASK}.jsonl", [PROMPTS[0], {"id": "1", "time": "2020-02-01", "user": "b"}])
    assert cs.main(["--prompts", str(repo / "prompts")]) == 1
    assert "1 rows without a `system` or `user` text" in capsys.readouterr().out


def test_receipt_needs_the_prompts_not_just_their_published_checksum():
    rows = many(3)
    header = hashlib.sha256(json.dumps(["householdbench prompt receipt", "a", TASK]).encode() + b"\n")
    header.update(cs.prompt_checksum(rows).encode())
    assert cs.receipt("a", TASK, rows) != header.hexdigest()


def test_receipt_depends_on_the_name_and_the_prompts():
    rows = many(3)
    assert cs.receipt("a", TASK, rows) != cs.receipt("b", TASK, rows)
    assert cs.receipt("a", TASK, rows) != cs.receipt("a", TASK, revised(rows, [1]))
    assert cs.receipt("a", TASK, rows) == cs.receipt("a", TASK, rows[::-1])


def test_published_checksums_cover_the_benchmark():
    checksums = cs.load_checksums()
    assert len(checksums) == 32
    assert sum(int(row["rows"]) for row in checksums.values()) == 6079
    for task in checksums:
        cs.get_task_spec(task)
    test_rows, groups = cs.load_test_rows(), cs.load_group_checksums()
    assert set(test_rows) == set(groups) == set(checksums)
    for task, expected in checksums.items():
        n = int(expected["rows"])
        assert sorted(test_rows[task].values()) == list(range(1, n + 1))
        assert set(groups[task]) == {group for names in cs.row_groups(task, n).values() for group in names}
