# Kaggle submissions

The first table lists strategies in this repository, oldest first, in US Eastern time. Other uploads are listed below. Public LB is accuracy on the 180 public test rows (one row = 0.56 points). Private scores are on 420 rows.

| # | Date (ET) | Who (Kaggle user) | File on Kaggle | Kaggle ID | Strategy folder | SHA-256 | Public LB |
|---|---|---|---|---|---|---|---|
| 1 | 2026-12-04 5:55 PM | Tarun (tarun802) | dl2-sub01.csv | 59365044 | [Sub01 · GRPO](strategies/grpo/sub01): historical only | 9fefd12513328b52757fdf718a4e064ff4b909285dd602d716b96a2073f49d4e | 0.97222 |
| 2 | 2026-12-04 6:04 PM | Tarun (tarun802) | dl2-sub02.csv | 59365230 | [Sub02 · GRPO + cosine](strategies/grpo/sub02): checkpoint-558 | 3cafce265cb52af0e2bea324b44ada79ad6eed79e6ce98940820ba40e41799cf | 0.98333 |
| 3 | 2026-12-04 6:35 PM | George (georgesale) | submission.csv | 59365874 | [rft_v1](strategies/rft_v1): RFT v1; generation examples replaced in v2 (clean) | fcc8c44953c826293c1fadde7f3cd0170a335a25ad17972b074d749adac9ee30 | 0.97222 |
| 4 | 2026-12-05 6:34 PM | George (georgesale) | submission.csv | 59412540 | [rft_clean](strategies/rft_clean): RFT v2 (clean), seed 1 | 6eef42aa3cb4b56a5dd4f75602a4358fc732bd3902528f0fb99bbe77d9087363 | 0.97777 |
| 5 | 2026-12-05 9:13 PM | George (georgesale) | submission.csv | 59418175 | [grpo_clean](strategies/grpo_clean): row 2's recipe with a clean prompt, seed 0 | ed96ba1416a00d32cee5dc202ecb50768b47dae6133c26143fdd7cacb1519d01 | 0.98333 |
| 6 | 2026-12-11 5:36 PM | Tarun (tarun802) | dl2-sub03.csv | not recorded | [Sub03 · SFT + GRPO](strategies/grpo/sub03): SFT + GRPO, seed 1 | 0c6b368fded0f2a51e252f90c7f04706b9bb4aec0ad3f9ffcdfc002a6995983e | 0.98888 |

Rows 1 and 2: the handout gives the full problem `23 * 14 - 37`. Our worked decomposition contains `23 * 4`, which also appears as test_0486. Row 1 additionally overlaps a validation problem and is historical only. Row 2 removes that validation example, not the shared sub-step. This disclosure is not a claim of TA approval.

Row 5: The row-2 recipe rerun with new numbers in the prompt's examples. None of them, and no step inside them, is a val or test question. Its code is in its folder exactly as it ran.

Row 3: RFT v1 sampled its training answers with worked examples that we later found had two sub-steps equal to test questions. The examples only appeared in the sampling prompt, never at inference. Its code is in this repo exactly as it ran. We replaced the examples for v2 (row 4). Row 3 is historical only.

## Private results

Source: the team's December 15 experiment log of Kaggle API results. The reported **team score was 0.99285 (417/420)**. Both row 2 and Bhagyashree's 00:47 UTC upload scored 0.99285. Scores alone do not identify the selected files.

| Row | Strategy | Private |
|---:|---|---:|
| 1 | Sub01 | 0.97857 |
| 2 | Sub02 | 0.99285 |
| 3 | rft_v1 | 0.97619 |
| 4 | rft_clean | 0.98571 |
| 5 | grpo_clean | 0.99047 |
| 6 | Sub03 | 0.99047 |

### Other team uploads

Bhagyashree's uploads are recorded here from the same log. Their strategy files and hashes are not included in this snapshot. Times in this table are **UTC**.

| Date and time (UTC, 2026) | File if recorded | Public | Private |
|---|---|---:|---:|
| Dec 6 21:39 | — | 0.91666 | 0.95000 |
| Dec 13 23:10 | — | 0.94444 | 0.95714 |
| Dec 13 23:30 | — | 0.94444 | 0.96904 |
| Dec 14 00:09 | — | 0.94444 | 0.96428 |
| Dec 14 00:47 | submission_batched.csv | 0.98333 | 0.99285 |
| Dec 14 02:28 | submission_batched (1).csv | 0.98333 | 0.99523 |

The 0.99523 upload was not selected. It is not the team's leaderboard score.

The strategy record and reproducibility artifacts for `submission_batched (1).csv` are in [bhagyashree_scratchpad](strategies/bhagyashree_scratchpad).
