# Preparing a submission, step by step

This guide is for people and coding agents. The [top-level README](../README.md) has the
overview and the rules.

## If we run it

Copy `_template/` to `<your_model>/`, set `run_by: householdbench`, fill in the model and its
settings, and open a pull request. The model must have a public API or open weights on
Hugging Face. We add the predictions and the scores to your pull request.

## If you run it

The commands assume that this repository and the code repository sit side by side.

### 1. Set up

```bash
git clone https://github.com/<you>/householdbench_leaderboard.git   # your fork
git clone https://github.com/Jn-Huang/householdbench_eval.git
cd householdbench_eval
uv sync --extra pipeline
```

### 2. Get the 32 test prompt files

Fifteen tasks use surveys we can't redistribute. Rebuild them first, following
[Rebuilding all 32 tasks](https://github.com/Jn-Huang/householdbench_eval#rebuilding-all-32-tasks).
You need to register with the survey providers and download 13 files yourself. One full rebuild
took about 25 minutes on 48 CPUs and used up to 132 GiB of memory. `--jobs N` uses less memory but
takes longer.

Then download the 17 released tasks into the same folder, replacing the rebuilt copies:

```bash
uv run --with huggingface_hub hf download householdbench/householdbench-eval \
  --repo-type dataset --exclude "data/*" --local-dir data/householdbench_evalsample
```

Keep this order. On Linux the rebuild rounds one number differently in 10 `cons_cex_total` prompts,
and the downloaded file has the right ones.

Check that you have exactly the benchmark's prompts:

```bash
cd ../householdbench_leaderboard
uv run check_submission.py --prompts ../householdbench_eval/data/householdbench_evalsample/pre_cutoff
```

Run it right after the rebuild. It should print `32 of 32 tasks match the benchmark.` The script
compares each task with [`prompt_checksums.csv`](../prompt_checksums.csv): a SHA-256 over the `id`,
`time`, `system` and `user` of every row, sorted by `id` and `time`. Row order and other fields
don't matter. [`test_rows.csv`](../test_rows.csv) lists each task's test rows by a hash of `id` and
`time`, and [`prompt_groups.csv`](../prompt_groups.csv) holds the same checksum over groups of 10 to
12 rows, so the script can name the rows that differ. No checksum covers a single row, so none of them
can be used to recover survey answers.

Survey providers revise their data. IPUMS CPS only serves its current revision, and the October
2026 one gives the right test prompts. If a revision leaves a few rows of a rebuilt task different
or missing, up to 5% of the task (10 of 200 rows) is allowed, and the script names those rows. Rows
that differ stay in your submission and are scored as usual; missing rows count as invalid answers.
The 17 downloaded tasks must match exactly. If more differ, compare your extract with the
variables, samples and formats in the code repository's
[`scripts/README.md`](https://github.com/Jn-Huang/householdbench_eval/blob/main/scripts/README.md#manual-downloads),
then open an issue here with the script's output.

### 3. Run your method

Send only `system` and `user` to a model. The same files also hold the answers (`assistant`).
To query a model through [OpenRouter](https://openrouter.ai), set `OPENROUTER_API_KEY` and run:

```bash
cd ../householdbench_eval
uv run household-bench-eval generate \
  --model <model> \
  --prompts-dir data/householdbench_evalsample/pre_cutoff \
  --output-dir predictions/<your_model>/pre_cutoff
```

Add `--max-rows-per-task 5` first for a cheap trial that shows the cost. Use a different output
folder for the trial. For another OpenAI-compatible server, such as a local vLLM, use `--api-base`
and `--api-key-env`. All options are in
[`docs/generate.md`](https://github.com/Jn-Huang/householdbench_eval/blob/main/docs/generate.md).

With your own code, write one `<task>.jsonl` per task, with one line per prompt:

```json
{"id": "70102645", "time": "2019-12-01", "prediction": "[-2.0]"}
```

- `id` and `time` are copied from the prompt. Together they identify the row.
- `prediction` is the model's raw answer, as a string. `uv run household-bench-eval describe --task <task>`
  prints the answer format of a task.
- Every prompt needs a row. If the model gave no answer, use an empty string.

### 4. Check and write the submission

```bash
cd ../householdbench_leaderboard
uv run check_submission.py \
  --prompts ../householdbench_eval/data/householdbench_evalsample/pre_cutoff \
  --predictions ../householdbench_eval/predictions/<your_model>/pre_cutoff \
  --name <your_model>
```

The script checks the prompts again, checks that every row is there exactly once, and writes
`submissions/<your_model>/predictions/<task>.jsonl` (about 0.5 MB in total). Those files hold only
`id`, `time` and the final answer. It also writes `prompt_check.csv`: for each task, the rows that
differ or are missing and a receipt, a checksum of your matching prompts and your submission's
name. We recompute the receipt from the benchmark's prompts to confirm which prompts you used. An answer the scorer can't read is written as an empty string
and counts as invalid; the script prints how many there are. Commit these files, not your raw ones.
If your folder has no `settings.yaml` yet, the script adds the template.

### 5. Fill in `settings.yaml`

| Field | What to write |
|---|---|
| `name` | The name to show on the leaderboard |
| `run_by` | `self`, or `householdbench` if you want us to run it |
| `model` | API model ID or Hugging Face repository. Leave empty for other methods |
| `link` | Optional: paper, code or model page |
| `settings` | What someone needs to get the same predictions again. Add or remove fields to fit your method |
| `training_data` | What you trained or tuned on, for example "HouseholdBench training split". `none` if nothing |
| `notes` | Anything else, such as changes to the prompts or how several answers were combined |

### 6. Open the pull request

Your pull request should only add files under `submissions/<your_model>/`:

```text
submissions/<your_model>/
  settings.yaml
  prompt_check.csv
  predictions/
    cons_cex_categories.jsonl
    ...                          32 files
```

A check runs on every pull request (`check_pull_request.py`). It needs no survey data: it checks
the files, the rows, the answers and the number of rows that differ. Before merging, we also
recompute your receipts from the benchmark's prompts. If you want us to run your model, the folder
holds only `settings.yaml`.

## Notes for coding agents

- Stop and ask the person before you register with a survey provider, accept its terms, or start a
  paid run.
- Don't edit `prompt_checksums.csv`, `prompt_groups.csv`, `test_rows.csv` or the prompts to make a
  check pass, and don't edit `prompt_check.csv` by hand.
- Ask the person what the model was trained on. Don't guess `training_data`.
- Don't blank or drop answers. If many are invalid, tell the person.
- Never commit prompts, raw survey files, raw model outputs or reasoning.
