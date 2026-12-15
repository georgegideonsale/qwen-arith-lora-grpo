# Kaggle submissions

One row per file we uploaded, oldest first. Times are US Eastern. Public LB is accuracy on the 180 public test rows (one row = 0.56 points). Kaggle shows the private score only after the deadline.

| # | Date (ET) | Who (Kaggle user) | File on Kaggle | Kaggle ID | Strategy folder | SHA-256 | Public LB |
|---|---|---|---|---|---|---|---|
| 1 | 2026-12-04 5:55 PM | Tarun (tarun802) | dl2-sub01.csv | 59365044 | [tarun/sub01](strategies/tarun/sub01): historical only | 9fefd12513328b52757fdf718a4e064ff4b909285dd602d716b96a2073f49d4e | 0.97222 |
| 2 | 2026-12-04 6:04 PM | Tarun (tarun802) | dl2-sub02.csv | 59365230 | [tarun/sub02](strategies/tarun/sub02): adapter replay pending | 3cafce265cb52af0e2bea324b44ada79ad6eed79e6ce98940820ba40e41799cf | 0.98333 |
| 3 | 2026-12-04 6:35 PM | George (georgesale) | submission.csv | 59365874 | [rft_v1](strategies/rft_v1): RFT v1; generation examples replaced in v2 (clean) | fcc8c44953c826293c1fadde7f3cd0170a335a25ad17972b074d749adac9ee30 | 0.97222 |
| 4 | 2026-12-05 6:34 PM | George (georgesale) | submission.csv | 59412540 | [rft_clean](strategies/rft_clean): RFT v2 (clean), seed 1 | 6eef42aa3cb4b56a5dd4f75602a4358fc732bd3902528f0fb99bbe77d9087363 | 0.97777 |
| 5 | 2026-12-05 9:13 PM | George (georgesale) | submission.csv | 59418175 | [tarun_clean](strategies/tarun_clean): row 2's recipe with a clean prompt, seed 0 | ed96ba1416a00d32cee5dc202ecb50768b47dae6133c26143fdd7cacb1519d01 | 0.98333 |

Rows 1 and 2: both prompts use a worked example from the course handout, and one step inside it is also a test question. Row 1's prompt also has an example built from a validation question, so row 1 is kept for the record only. Row 2 drops the validation overlap, and we'll ask the TA about the handout step. Tarun's folders hold the original csv files and val metrics. Replaying his exact adapters is still pending.

Row 5: Tarun's row-2 recipe rerun with new numbers in the prompt's examples. None of them, and no step inside them, is a val or test question. Its code is in its folder exactly as it ran.

Row 3: RFT v1 sampled its training answers with worked examples that we later found had two sub-steps equal to test questions. The examples only appeared in the sampling prompt, never at inference. Its code is in this repo exactly as it ran. We replaced the examples for v2 (row 4). Row 3 won't be one of our final picks.

## Locally generated, not recorded as Kaggle uploads

Bhagyashree's scratchpad SFT→GRPO run generated `submission_batched (1).csv` (SHA-256 `4b6401ac252e880d7918fc1a30f52f7c1e2564c6db43f0bbc5f27abb3386fabb`) and scored **0.98333** on the public leaderboard. No Kaggle ID or submission time was supplied, so it is not assigned a row in the table above. Its strategy record, validation metrics, adapter architecture, and the comparison with the earlier `submission_batched.csv` are in [bhagyashree_scratchpad](strategies/bhagyashree_scratchpad).

## Final selections

Not chosen yet. Kaggle ranks a team by the best private score among at most 2 selected submissions, and a pick has to come from a strategy folder in this repo that reproduces.
