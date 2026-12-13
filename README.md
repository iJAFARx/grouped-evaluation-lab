# Grouped Evaluation Lab

Compare two sets of slide-level regression predictions while keeping presentations intact. This small Python project demonstrates two evaluation practices from my M.Eng. research on student presentation slides: checking for leakage across splits and resampling whole presentations when comparing models.

[Research portfolio](https://ijafarx.github.io/research-portfolio/#thesis) · [GitHub profile](https://github.com/iJAFARx)

## Run the example

Requires Python 3.10 or newer. The example uses the standard library.

```bash
git clone https://github.com/iJAFARx/grouped-evaluation-lab.git
cd grouped-evaluation-lab
python3 evaluate.py synthetic-predictions.csv
python3 -m unittest -v
```

The included data are fictional. The CSV contains targets and precomputed predictions, so the evaluator can run without model weights, student records, or a GPU.

| Example result | Value |
| --- | ---: |
| Held-out presentations | 8 |
| Held-out slides | 28 |
| Baseline MAE | 0.11836 |
| Candidate MAE | 0.05926 |
| Candidate minus baseline MAE | −0.05911 |
| 95% paired presentation-bootstrap interval | [−0.09920, −0.02328] |

## Evaluation

1. Validate presentation and slide IDs, split labels, and numeric values. Reject a presentation that appears in multiple splits.
2. Calculate mean absolute error (MAE) over the held-out slides for each model. Each slide has equal weight.
3. Draw whole held-out presentations with replacement. Use the same draw for both models and recalculate their MAE difference.
4. Report the 2.5th and 97.5th percentiles of the differences. Negative values favor the candidate on this error metric.

Use `--samples` and `--seed` to change the bootstrap settings. The default is 2,000 samples and seed 1729.

## Input format

| Column | Meaning |
| --- | --- |
| `presentation` | Stable presentation ID |
| `slide` | Slide ID, unique within the presentation |
| `split` | `train`, `validation`, or `test` |
| `target` | Reference score |
| `baseline` | Baseline prediction |
| `candidate` | Candidate prediction |

Provide all split assignments for the evaluator to detect shared presentations. The check relies on consistent presentation IDs. Reused slides assigned to different presentation IDs and upstream training contamination require separate checks. The interval is illustrative because the sample is small and the predictions were constructed for the example. The [thesis summary](https://ijafarx.github.io/research-portfolio/#thesis) contains the research results.
