# Kaggle submissions

One row per file we uploaded, oldest first. Public LB is accuracy on the 180 public test rows (one row = 0.56 points). Kaggle shows the private score only after the deadline.

| # | Date (UTC) | Who (Kaggle user) | File on Kaggle | Kaggle ID | Strategy folder | SHA-256 | Public LB |
|---|---|---|---|---|---|---|---|
| 1 | 2026-12-04 22:55 | Tarun (tarun802) | dl2-sub01.csv | 59365044 | [tarun/sub01](strategies/tarun/sub01) (historical only) | 9fefd12513328b52757fdf718a4e064ff4b909285dd602d716b96a2073f49d4e | 0.97222 |
| 2 | 2026-12-04 23:04 | Tarun (tarun802) | dl2-sub02.csv | 59365230 | [tarun/sub02](strategies/tarun/sub02) (replay pending) | 3cafce265cb52af0e2bea324b44ada79ad6eed79e6ce98940820ba40e41799cf | 0.98333 |
| 3 | 2026-12-04 23:35 | George (georgesale) | submission.csv | 59365874 | [rft_v1](strategies/rft_v1): RFT v1; generation examples replaced in v2 (clean) | fcc8c44953c826293c1fadde7f3cd0170a335a25ad17972b074d749adac9ee30 | 0.97222 |

Row 3: RFT v1 sampled its training answers with worked examples that we later found had two sub-steps equal to test questions. The examples only appeared in the sampling prompt, never at inference. Its code is in this repo exactly as it ran. We replaced the examples for v2, which isn't submitted yet. Row 3 won't be one of our final picks.

Row 1 is an archived run with a known validation-product overlap and a handout example containing a test sub-step, and is historical only. Row 2 removes the validation-product overlap but still uses the course handout example that contains a test sub-step; confirm eligibility with the TA. Its original CSV and metrics are archived, but exact adapter replay is pending.

## Final selections

Not chosen yet. Kaggle ranks a team by the best private score among at most 2 selected submissions, and a pick has to come from a strategy folder in this repo that reproduces.
