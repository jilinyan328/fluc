# Cross-assay prediction of firefly luciferase inhibition

A compound that inhibits firefly luciferase (FLuc) in one assay can show little inhibition when the detection reagent changes. This repository contains the code for matching compounds across assays and predicting which inhibitors will remain active in a second assay.

The baseline ranks compounds by measured inhibition at 10 µM in the source assay. The models use the full concentration–response curve, molecular structure, or both. In the top 1%, tuned LightGBM recovered 107 more ATPLite hits than the baseline and three more PKLight hits. For Kinase-Glo, the single-dose baseline achieved higher average precision than tuned LightGBM using curves, descriptors and fingerprints (0.1702 versus 0.0735).

## Quick start

The study used Python 3.12. Run these commands from the repository root.

```bash
python src/preprocessing.py
python src/models.py
```

Preprocessing downloads assay records to `raw/` and writes matched cohorts, features and scaffold folds to `data/`. The default run predicts ATPLite hits from purified FLuc measurements using fixed LightGBM settings. Run `python src/models.py --help` to see the available comparisons.

## Assays and prediction tasks

The analysis covers **28 pairs of assays** drawn from 15 [PubChem BioAssay](https://pubchem.ncbi.nlm.nih.gov/) records and two [European Chemical Biology Database](https://ecbd.eu/) screens. Seven additional PubChem records contribute structures to scaffold grouping. Use the PubChem identifiers below with `--source` and `--target` to select a pair.

| Source assay | Target assay | Parent compounds | Target hits |
| --- | --- | ---: | ---: |
| [Purified FLuc · 588342](https://pubchem.ncbi.nlm.nih.gov/bioassay/588342) | [ATPLite · 1006](https://pubchem.ncbi.nlm.nih.gov/bioassay/1006) | 193,311 | 2,935 |
| Purified FLuc · 588342 | [PKLight · 411](https://pubchem.ncbi.nlm.nih.gov/bioassay/411) | 60,800 | 421 |
| PKLight · 411 | [Kinase-Glo · 1379](https://pubchem.ncbi.nlm.nih.gov/bioassay/1379) | 62,393 | 40 |

For these tasks, a hit requires more than 50% inhibition at 10 µM in the target assay. When measured doses bracket 10 µM, the code interpolates inhibition on the log-concentration scale. Pairs involving SteadyLite HTS use its single screening concentration of 5.9 µM.

Two shared cohorts keep the compounds fixed across comparisons. `--cohort three` selects the 60,205 parents measured in purified FLuc, ATPLite and PKLight. `--cohort four` selects the 57,989 also measured in Kinase-Glo. In the four-assay cohort, `--train-source` and `--test-source` switch the source of the curves while keeping the fitted LightGBM model and the ATPLite target fixed.

## Features and models

| Input | Information supplied to the model |
| --- | --- |
| `dose` | Source inhibition at 10 µM |
| `curve` | 26 features describing response magnitude, slope, curve shape, fit quality and dose coverage |
| `descriptors` | 41 physicochemical properties and structural alerts |
| `fingerprint` | A 2,048-bit Morgan fingerprint of the standardized parent, computed at radius 3 |

The default model combines `curve`, `descriptors` and `fingerprint`. Use `--features` to change the inputs. The `curve` features already include the single-dose measurement.

`--model lightgbm` uses fixed tree parameters. `--model tuned` selects among 48 LightGBM configurations, and `--model logistic` selects the strength of L2 regularization. Both searches select parameters by average precision on predictions pooled across three inner scaffold folds.

## Evaluation and outputs

Five outer folds keep compounds from the same scaffold group together. Each compound receives a prediction from a model trained on the other four folds. We report average precision, AUROC, and the hit count and enrichment factor in the top 1%. The default 95% intervals use 5,000 paired bootstrap samples of scaffold groups.

| Output | Contents |
| --- | --- |
| `data/alignment.csv` | Shared hits and disagreements before and after matching concentrations and thresholds |
| `predictions.csv` | Parent identifiers, assay sample IDs, scaffold groups, folds, target labels and predictions |
| `metrics.csv` | Baseline and model scores, their paired differences and confidence intervals |

Predictions and metrics are grouped by model configuration under `results/`. Differences equal the model score minus the single-dose baseline.

## Repository layout

| File | Role |
| --- | --- |
| [`src/preprocessing.py`](src/preprocessing.py) | Public data retrieval, compound matching and fold assignment |
| [`src/features.py`](src/features.py) | Dose interpolation, curve fitting and molecular features |
| [`src/models.py`](src/models.py) | Model training, parameter selection and transfer between assays |
| [`src/evaluation.py`](src/evaluation.py) | Ranking metrics, tied scores and paired scaffold resampling |
