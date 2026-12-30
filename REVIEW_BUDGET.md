# Journal emotion classification and review capacity

**Varsha S Rao** · Individual assessment project · Task by **ArvyaX**

## What the original rule flagged

The combined random forest missed **416 of 1,200** assigned emotion labels in grouped cross-validation. Its original rule flagged predictions with a top score below 0.40. That put 490 predictions in the review queue, including 333 errors and 157 correct predictions.

The queue contained **80.05% of all errors** and took up **40.83% of the validation set**. Of the 710 predictions outside the queue, 83 were wrong. The reported 88.31% accuracy applies to those 710 predictions only.

| Cutoff | Flagged | Errors flagged | Correct flagged | Errors left outside |
|---:|---:|---:|---:|---:|
| 0.29 | 200 | 149 | 51 | 267 |
| 0.39 | 469 | 318 | 151 | 98 |
| 0.40 | 490 | 333 | 157 | 83 |
| 0.50 | 661 | 390 | 271 | 26 |

Raising the cutoff from 0.40 to 0.50 adds **171 reviews**. Those additions contain 57 errors and 114 correct predictions. That works out to three extra reviews for each additional error flagged.

## How much fits in the queue?

The audit checks 101 saved cutoffs from 0.00 to 1.00. It selects the one that flags the most observed errors within the specified capacity. Ties favor fewer reviews, then the lower cutoff.

For example, a cap of 480 allows 469 flags at 0.39. Moving to 0.40 would exceed the cap by 10. The 11 unused places reflect the available score increments. The aggregates cannot split entries with the same score.

## What these numbers mean

The ArvyaX assessment used five validation folds with linked IDs or normalized text kept together. The [training code](experiment.py) records the number retained and the number correct at each cutoff in [the aggregate report](metrics.json). The audit subtracts these counts from the full totals. Scores equal to the cutoff stay outside the queue.

Only the combined forest's emotion labels are evaluated here. The original 0.40 rule was fixed in advance. Alternative cutoffs are retrospective comparisons on the same validation rows. The scores are uncalibrated. A new sample would be needed to check a chosen rule.

A flagged error is a mismatch with the assigned label. No human review outcomes were recorded, so the audit cannot estimate how many errors a reviewer would correct. The saved totals also cannot establish which labels benefit most at each cutoff.

## Run locally

Use the existing repository's metrics.json and Python 3.10 or later. The audit runs with the standard library alone.

```sh
python review_budget.py --capacity 480
python -m unittest -v test_review_budget
```

The script checks the confusion matrix, all cutoff counts and how the retained groups shrink. The tests include every integer capacity from 0 through 1,200. No workbooks, reflections, individual predictions, model files or retraining are required.
