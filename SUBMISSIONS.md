# Kaggle submissions

One row per file we uploaded, oldest first. Times are US Eastern. Public LB is accuracy on the 180 public test rows (one row = 0.56 points). Kaggle shows the private score only after the deadline.

| # | Date (ET) | Who (Kaggle user) | File on Kaggle | Kaggle ID | Strategy folder | SHA-256 | Public LB |
|---|---|---|---|---|---|---|---|
| 1 | 2026-12-04 5:55 PM | Tarun (tarun802) | dl2-sub01.csv | 59365044 | [tarun/sub01](strategies/tarun/sub01): historical only | 9fefd12513328b52757fdf718a4e064ff4b909285dd602d716b96a2073f49d4e | 0.97222 |
| 2 | 2026-12-04 6:04 PM | Tarun (tarun802) | dl2-sub02.csv | 59365230 | [tarun/sub02](strategies/tarun/sub02): adapter replay pending | 3cafce265cb52af0e2bea324b44ada79ad6eed79e6ce98940820ba40e41799cf | 0.98333 |
| 3 | 2026-12-04 6:35 PM | George (georgesale) | submission.csv | 59365874 | [rft_v1](strategies/rft_v1): RFT v1; generation examples replaced in v2 (clean) | fcc8c44953c826293c1fadde7f3cd0170a335a25ad17972b074d749adac9ee30 | 0.97222 |
| 4 | 2026-12-05 6:34 PM | George (georgesale) | submission.csv | 59412540 | [rft_clean](strategies/rft_clean): RFT v2 (clean), seed 1 | 6eef42aa3cb4b56a5dd4f75602a4358fc732bd3902528f0fb99bbe77d9087363 | 0.97777 |
| 5 | 2026-12-11 5:36 PM | Tarun (tarun802) | dl2-sub03.csv | not recorded | [tarun/sub03](strategies/tarun/sub03): SFT + GRPO, seed 1; adapter replay pending | 0c6b368fded0f2a51e252f90c7f04706b9bb4aec0ad3f9ffcdfc002a6995983e | 0.98888 |

Rows 1 and 2: both prompts use a worked example from the course handout, and one step inside it is also a test question. Row 1's prompt also has an example built from a validation question, so row 1 is kept for the record only. Row 2 drops the validation overlap, and we'll ask the TA about the handout step. Tarun's folders hold the original csv files and val metrics. Replaying his exact adapters is still pending.

Row 3: RFT v1 sampled its training answers with worked examples that we later found had two sub-steps equal to test questions. The examples only appeared in the sampling prompt, never at inference. Its code is in this repo exactly as it ran. We replaced the examples for v2 (row 4). Row 3 won't be one of our final picks.

Row 5: scripted SFT targets are from the training split only, followed by GRPO. The course professor confirmed scripted training-only SFT targets are permitted on Dec 11, provided there is no test leakage. Sub03 is a hedge next to Sub02, not a replacement; see its strategy README. The exact original-adapter replay is pending.

## Final selections

Not chosen yet. Kaggle ranks a team by the best private score among at most 2 selected submissions, and a pick has to come from a strategy folder in this repo that reproduces.
