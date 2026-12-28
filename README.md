# Journal emotion classification

**Varsha S Rao** · Individual assessment project · Task by **ArvyaX**

Can a journal reflection predict its assigned emotion label? Does adding sleep, energy, stress and session duration help? I tested both approaches on the same five validation folds. **Text alone had the highest state accuracy at 66.92%.** The original model that also used context reached 65.33%.

[Notebook](experiment.ipynb) · [Training and prediction](experiment.py) · [Gradio app](app.py) · [Aggregate results](metrics.json) · [Tests](test_experiment.py)

## What the model learned

| Approach | State accuracy | Macro F1 | Intensity MAE ↓ |
|:--|--:|--:|--:|
| Most common state and median intensity in each training fold | 18.00% | 0.051 | **1.179** |
| TF-IDF text only | **66.92%** | **0.671** | 1.440 |
| TF-IDF and four context inputs | 65.33% | 0.655 | 1.460 |

The combined forest correctly classified **784 of 1,200** held-out rows. State accuracy ranged from 63.18% to 66.67% across folds. The text-only advantage was 1.58 percentage points using unrounded scores. This experiment does not establish that context is generally unhelpful.

Both forests made larger intensity errors than the simple median baseline. A predicted intensity is an experimental output on a 1–5 scale. I would use the median as the benchmark for any future ordinal model.

![Learning curves and six-class validation confusion matrix](performance.svg)

The training accuracy approached 100% while validation accuracy reached 65.33%. The largest single off-diagonal count was **23 focused entries classified as restless**. The learning curve varies the number of training rows. Each point averages the five folds.

## Data preview

I used the two Excel files supplied for the ArvyaX assessment and referenced in my Colab notebook. The training workbook's summary lists 120 rows. Reading its first worksheet, as the notebook does, returns **1,200 labeled rows**. The separate file contains **120 unlabeled inputs**. The results above come entirely from cross-validation on the first file.

| Labeled state | Rows | Correctly classified |
|:--|--:|--:|
| Calm | 216 | 141 |
| Focused | 193 | 129 |
| Mixed | 191 | 126 |
| Neutral | 201 | 129 |
| Overwhelmed | 190 | 123 |
| Restless | 209 | 136 |

There are 1,080 distinct record IDs and 916 distinct reflections after normalizing case, punctuation and whitespace. I connected rows that shared either value, including indirect links, into 797 groups. Each group stays in one validation fold. Record IDs are not verified writer identifiers, so the results cannot establish performance on unseen writers.

The source files are assessment samples. How the reflections were collected is unverified. This repository excludes the workbooks, journal entries, row-level outputs, learned vocabulary and fitted models.

## From a reflection to a suggestion

1. Fit TF-IDF on the training fold with a maximum of 500 features. For the combined model, add duration, sleep, energy and stress. Fill missing numbers using training-fold medians. Seven sleep values are missing.
2. Fit a multi-output random forest with 100 trees and seed 42. The targets are a six-class emotion label and an integer intensity from 1 through 5. The original Gradio form collects ambience, but the fitted transformer ignores it.
3. Evaluate with five shuffled, stratified group folds. Pool the predictions so every row contributes once. Compare the models on the same folds.
4. Flag a top state score below 0.40 using the original notebook rule. A fixed lookup maps the predicted state to a suggested activity and timing. Neither the threshold nor the recommendations have clinical validation.

At 0.40, the model flagged **490** validation predictions for review. Of the remaining **710**, **627** matched the state label (88.31%). This figure covers only 59.17% of rows. The forest scores are uncalibrated and cannot determine how someone actually feels.

## Local Gradio demo

![Gradio reflection form with no private entries](interface.png)

The original reflection form accepts text and five controls. The optional Workbook tab scores one input at a time without displaying the entry or record ID. Both modes use the combined forest fitted on all labeled rows. Gradio runs on localhost with public sharing disabled.

## Reproduce the assessment

Use Python 3.12. Place authorized copies of the following files under `data/` in the repository root.

- `Sample_arvyax_reflective_dataset.xlsx` contains the training data.
- `arvyax_test_inputs_120.xlsx` enables the optional batch export and Workbook tab.

The required columns are `id`, `journal_text`, `duration_min`, `sleep_hours`, `energy_level` and `stress_level`. The training file also requires `emotional_state` and `intensity`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-demo.txt
python -m unittest -v
python experiment.py
python plot_results.py
python app.py
```

Open the local address printed by Gradio. To create the original seven-column prediction file, run `python experiment.py --predict` with both workbooks present. Keep `runs/predictions.csv` private. The input file has no labels, so it supports inference only.

Without the private files, install [requirements.txt](requirements.txt) and run `python -m unittest -v` for checks on the committed counts, metrics, rules and notebook. Dataset-dependent tests skip automatically. The notebook contains the complete evaluation workflow and saves results under `runs/`. Only use a runtime authorized for the data.
