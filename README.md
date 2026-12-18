# HouseholdBench leaderboard submissions

Add a model or method to the [HouseholdBench](https://arxiv.org/abs/2610.07563)
[leaderboard](https://jn-huang.github.io/householdbench) by opening a pull request here.
There are two ways:

| | You run it | We run it |
|---|---|---|
| **Your pull request adds** | `settings.yaml` and predictions for all 32 tasks | `settings.yaml` |
| **You need** | The test prompts of all 32 tasks: 17 to download, 15 to rebuild with our code | A model with a public API or open weights |

We compute the scores and add your entry to the leaderboard.

## How to submit

1. Fork this repository and copy `submissions/_template/` to `submissions/<your_model>/`.
2. Fill in `settings.yaml`. If you want us to run the model, go to step 5.
3. Get the test prompts and run your method on them. Download 17 tasks from
   [Hugging Face](https://huggingface.co/datasets/householdbench/householdbench-eval). The other 15
   use surveys we can't share: get your own copies and
   [rebuild these tasks with our code](https://github.com/Jn-Huang/householdbench_eval#rebuilding-all-32-tasks).
4. Check your files. This also writes them in the submission format. Run it with only
   `--prompts` right after you get the prompts, to see whether they match:

   ```bash
   uv run check_submission.py --prompts <prompts> --predictions <predictions> --name <your_model>
   ```

5. Open a pull request.

[`submissions/README.md`](submissions/README.md) has every command and file format. You can
hand it to a coding agent.

## Rules

- Submissions cover all 32 tasks (6,079 pre-cutoff test prompts).
- Please don't train, tune or select models on the test rows.
- Please send every answer your method gave. We check the number of invalid answers before we accept an entry.
- Please don't add prompts, survey data or model reasoning to this repository. Some of the surveys
  don't allow redistribution. The check script leaves them out.
