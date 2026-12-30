# TrueOdds

You have a model and a few hundred labelled cases. Should you adjust its odds, and how?
Most fixes trust a small sample too much and make a good model worse. TrueOdds starts from the model's own odds and moves only as far as the evidence supports.

**With 100 to 1,000 labels, isotonic regression made the model clearly worse 72% of the time. The best rivals did so 8% to 14% of the time. TrueOdds did so 3% of the time, with the lowest average error of the methods that cover every dataset.** That is on 67 dataset families kept out of all design choices, with 716 trained models that include TabPFN, TabICL and deep vision networks. "Clearly worse" means the Brier score, summed over classes, rose by more than 0.001.

**The gain is not the same everywhere:** on boosted trees it was small and not clear (see [Where it does not win](#where-it-does-not-win)).

Paste your own model's odds at [the site](https://trueodds.mjeneidi.com) to check them in your browser, or use Python:

```python
from trueodds import Anchored, check

check(past_probabilities, past_outcomes)["advice"]  # "adjust", "leave alone" or "no clear gain"
fixed = Anchored().fit(past_probabilities, past_outcomes).predict(new_probabilities)
```

`trueodds.py` is one file and needs only NumPy. It takes one column for yes or no outcomes, or one column per class.

## Result

Average over 100, 300 and 1,000 labels. The first column is the change in Brier score times 1,000 against
the untouched model, so lower is better. "Clearly worse" means more than 1 point worse, and the next column more than 5 points.
The last column is how far TrueOdds is ahead, with a 95% interval that resamples whole dataset families.

| Method | Change | Worse | Clearly worse | Worse by 5 | TrueOdds ahead by |
|---|---:|---:|---:|---:|---:|
| **TrueOdds (anchored)** | -4.05 | 38% | 3% | 0.6% |  |
| Strongest rival: cautious picker (two classes), structured vector scaling (more) | -3.33 | 24% | 14% | 4.4% | 0.72 (0.31 to 1.09) |
| Cautious picker: best of five by cross-validation, only if clearly better | -2.96 | 10% | 8% | 3.4% | 1.09 (0.73 to 1.65) |
| Temperature scaling | -2.94 | 52% | 19% | 3.5% | 1.11 (0.65 to 1.79) |
| Picker: best of five by cross-validation | -2.08 | 31% | 23% | 10.6% | 1.97 (1.65 to 2.35) |
| Quadratic scaling (two classes), structured vector scaling (more) | -1.70 | 62% | 39% | 15.2% | 2.35 (1.75 to 2.92) |
| Quadratic scaling (two classes), structured matrix scaling (more) | -1.30 | 65% | 44% | 18.7% | 2.75 (2.06 to 3.38) |
| Beta calibration | -0.28 | 66% | 48% | 20.1% | 3.78 (3.09 to 4.58) |
| Leave the model alone | 0.00 | 0% | 0% | 0.0% | 4.05 (1.90 to 6.84) |
| Platt scaling | +2.22 | 72% | 52% | 25.4% | 6.27 (3.84 to 9.40) |
| Isotonic regression (the old TrueOdds headline) | +3.27 | 80% | 72% | 39.6% | 7.32 (6.39 to 8.27) |

These numbers are for always applying the correction. The strongest rival joins two methods and was put together by
a reviewer after the results were known. I report it because it is the closest.

TrueOdds also removed 75% (60% to 86%) of the squared calibration error, measured with the
[debiased estimator](https://arxiv.org/abs/1909.10155) on equal-count bins.

By number of labels:

| Labels | TrueOdds | Strongest rival | Cautious picker | Temperature | Quadratic / matrix | Isotonic |
|---|---:|---:|---:|---:|---:|---:|
| 100 | -3.44 | -2.03 | -1.52 | -1.96 | +3.12 | +10.36 |
| 300 | -4.13 | -3.58 | -3.20 | -3.29 | -2.67 | +1.72 |
| 1000 | -4.58 | -4.38 | -4.18 | -3.57 | -4.36 | -2.26 |
| All, up to 10,000 | -5.22 | -4.96 | -4.88 | -3.70 | -5.39 | -4.43 |

With 1,000 labels the lead over the strongest rival is 0.20 (-0.19 to 0.60), which is not clear.

### Should you follow the check?

The site and `check()` say "adjust" only when a five-fold test on your own cases shows a clear gain. I tested that advice as
its own policy on the 483 two-class models from the final part: correct only on "adjust", otherwise change nothing.

| Policy, two classes | Change | Worse | Clearly worse |
|---|---:|---:|---:|
| **Follow the check** | -1.05 | 0.7% | 0.4% |
| Always apply TrueOdds | -1.36 | 38.6% | 3.6% |
| Cautious picker | -0.61 | 8.9% | 6.9% |
| Temperature scaling | -0.32 | 54.3% | 20.0% |
| Leave the model alone | 0.00 | 0.0% | 0.0% |

"Adjust" was right on new cases 90% of the time (83% to 95%, over 32 families), and 83% of the time with 100 labels. The worst miss
cost 18 points. It is a careful rule: it said "adjust" in 299 of 4,347 checks. So follow the check if a worse model
is costly, and always apply TrueOdds if you want the lowest average error.
This is an extra check, not a new hidden test. The rule was fixed beforehand, but the final data had been used once and a
reviewer had already tried the advice on it.

### Where it does not win

- **On boosted trees the gain is small and not clear.** For CatBoost, LightGBM and XGBoost the change was -0.20 (-0.60 to 0.09).
  Every rival in the table made them worse on average, so leaving them alone is a fair choice.
- **A few families carry the average.** Half of them gained less than 0.6 points. Without the five largest gains the
  average is -1.51, not -4.05. The big gains come from models that start badly calibrated.
- **Above two classes**, structured vector scaling is close: TrueOdds leads by 0.65 (-0.46 to 1.61), so the lead is not clear.
- **On the four vision datasets with 4 to 10 classes**, structured vector scaling is better by 3.45 (0.39 to 6.44).
- **With all calibration cases**, it ties with quadratic plus matrix scaling, which is 0.17 ahead (-0.41 to 0.72).
- **It still makes the model worse 38% of the time, mostly by a little.** The cautious picker does so less often (10%) because it usually changes nothing, but its misses are larger.
- **On good models the gain is small.** On modern tabular models with more than two classes it was 0.05 points.

### When the world drifts

Ten city record sets (crashes, inspections, 311 calls, animal shelters, ambulances). The model was trained and
calibrated up to two years after the start. More than a year later 100 to 1,000 fresh labels arrive, and the test is
the period after that. TrueOdds learns from the old labels, then from the fresh ones starting at that result.

| Method | Change | TrueOdds ahead by |
|---|---:|---:|
| **TrueOdds, old labels then fresh ones** | -30.41 |  |
| Beta calibration on fresh labels | -29.12 | 1.29 (-0.79 to 3.50) |
| TrueOdds on fresh labels only | -27.51 | 2.90 (1.69 to 4.14) |
| Isotonic on fresh labels | -22.93 | 7.48 (5.13 to 9.93) |
| Beta calibration on old and fresh labels together | -20.64 | 9.77 (-1.16 to 26.06) |
| Keep the old beta correction | -16.17 | 14.24 (-0.64 to 37.94) |
| Temperature scaling on fresh labels | -16.12 | 14.29 (-0.47 to 34.16) |
| Leave the model alone | 0.00 | 30.41 (7.41 to 60.49) |

The lead over refitting beta calibration on fresh labels is not clear, so I do not claim one.
With ten sources the intervals are wide.

## How it works

1. **Start from the model.** The correction is added to the model's own log odds.
2. **Pull toward "no change".** A prior keeps the correction small until the labels disagree with it.
3. **Average, do not pick.** 18 corrections from timid to bold, some with bends, plus "leave it alone", are
   weighted by how well each explains the labels (Laplace evidence).

This is Bayesian logistic calibration with a prior centred on the identity. The parts are known. The
contribution is the combination, settings that carried over to unseen datasets, and the test. Removing one part at a time on the final data:

| Part removed | Error added |
|---|---:|
| The pull toward "no change" (a nearly free fit instead) | 3.38 (2.54 to 4.36) |
| Averaging (one fixed middle strength instead) | 1.47 (1.08 to 1.84) |
| Bends | 0.17 (0.03 to 0.35) |
| A small extra slope and bias (per class above two classes) | 0.12 (0.01 to 0.29) |
| The extra vote for "leave it alone" | 0.04 (0.00 to 0.08) |

## How the test was kept fair

- [PLAN.md](PLAN.md) and the frozen method were committed before any final prediction was read.
- Settings were chosen on 24 other dataset families with classical models only. `bench/split.csv` lists both sides.
- Predictions come from [CalArena](https://huggingface.co/datasets/probkit/CalArena), so nobody here trained or tuned the models.
  I had read its published rankings of existing methods, and used them to choose rivals.
- One overlap remains. NASA software defect sets sit on both sides: pc2 in development, mc1 and jm1 in the final part.
  Without them the result is the same: -4.16 on 65 families, 1.11 (0.73 to 1.67) ahead of the cautious picker.
- Structured scaling and quadratic scaling run from their authors' package. On 128 development tasks every rival's
  average Brier score matched CalArena's own published scores within about 0.1 point.
- In the drift test, outcomes recorded too late to be known are dropped.

## Reproduce

Check every published number from the saved scores, offline:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python bench/report.py bench/results/final.csv.gz /tmp/final.json
python bench/report.py bench/results/drift.csv.gz /tmp/drift.json
python -B -m unittest discover -s tests
node --test tests/app.test.js
```

Rerun the whole benchmark (Python 3.13, about 240 MB of downloads, roughly two hours of processor time):

```bash
pip install -r bench/requirements.txt
python bench/data.py
python bench/run.py final --out final.csv
python bench/advice.py final advice.csv
python bench/shift.py final && python bench/shift.py final drift.csv
```

City records can be corrected by their owners, so a new download may differ slightly from the saved drift scores.

The site is static: `python3 -m http.server 8080`, then open `http://localhost:8080`. It has no backend, stores
nothing and sends nothing. A test checks that the browser and Python versions give the same odds.

## The lab and the first study

The lab on the site runs raw, temperature, isotonic and anchored odds on UCI Adult and lets you change the number of
labels, the bins and the cost of each mistake. Adult was a development dataset, so it is a demonstration, not evidence.

### Adult data

[UCI Adult](https://archive.ics.uci.edu/dataset/2/adult) contains 48,842 census-derived records and
a binary target for annual income above $50K. Becker and Kohavi published the dataset through the
UCI Machine Learning Repository under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), DOI
[10.24432/C5XW20](https://doi.org/10.24432/C5XW20).

The builder combines both UCI files and makes a stratified 60/20/20 split with seed 2027.
It keeps all 29,305 training rows. It checks calibration rows next and test rows last.
It drops a row if all 14 features match a row already kept, regardless of the label.
This removes 14 calibration rows and 17 test rows. Exact matches cannot identify individuals.
Only the training rows inform preprocessing and classifier fitting.

The comparison uses the original four-decimal predictions for the retained rows.
Both methods fit on the same 9,754 calibration cases. All scores use the same 9,752 test cases.
Gaussian naive Bayes uses `var_smoothing=0.1`.

### The first study: UCI Adult

This was the original TrueOdds result. Isotonic regression cut expected calibration error for Gaussian
naive Bayes by 91.6%, from 0.1369 to 0.0115, on 9,752 held-out cases. That is an easy win: the model
starts badly wrong and the fix had 9,754 labels. The table uses 10 equal-width bins. Raw is the original model output, Temp is temperature
scaling and Iso is isotonic regression. Lower scores are better except for rank AUC.

| Model | Probabilities | ECE | Brier | Log loss | Rank AUC |
|---|---:|---:|---:|---:|---:|
| Logistic regression | Raw | 0.0089 | 0.1029 | 0.3215 | 0.9047 |
| Logistic regression | Temp | 0.0101 | 0.1029 | 0.3216 | 0.9047 |
| Logistic regression | Iso | 0.0074 | 0.1030 | 0.3302 | 0.9044 |
| Random forest | Raw | 0.0223 | 0.0954 | 0.3043 | 0.9168 |
| Random forest | Temp | 0.0151 | 0.0946 | 0.3012 | 0.9168 |
| Random forest | Iso | 0.0088 | 0.0944 | 0.3043 | 0.9162 |
| Gradient boosting | Raw | 0.0190 | 0.0932 | 0.2984 | 0.9183 |
| Gradient boosting | Temp | 0.0151 | 0.0931 | 0.2958 | 0.9183 |
| Gradient boosting | Iso | 0.0127 | 0.0930 | 0.3010 | 0.9181 |
| Gaussian naive Bayes | Raw | 0.1369 | 0.1516 | 0.7703 | 0.8876 |
| Gaussian naive Bayes | Temp | 0.1082 | 0.1287 | 0.4159 | 0.8876 |
| Gaussian naive Bayes | Iso | 0.0115 | 0.1123 | 0.3484 | 0.8873 |

The percentage reduction uses unrounded ECE values, `100 * (1 - Iso / Raw)`.
Isotonic regression lowered ECE for all four models. It increased log loss for logistic
regression and gradient boosting. Both adjustments made logistic regression's log loss worse.

The [paired predictions](data/paired.csv) behind the site example use the same 335 test
cases throughout. Their raw naive Bayes probabilities were at least 70% and below 80%.
The mean forecast fell from 75% to 39%. Income exceeded $50K in 130 cases (39%).
The first column indexes the test arrays from zero.

## Limits

- The benchmark is tabular data plus four vision datasets, with 2 to 26 classes and at least 1,000 calibration cases to draw from.
- Brier points are summed over classes. For two classes that is twice the usual Brier score. The site uses the same summed scale, except in the lab.
- The labels used to adjust must look like the cases you will score. The drift test shows how much old labels can miss.
- A higher original chance can become a lower adjusted one, and the site says so when it happens. I tested forcing a
  steady rise on development data. It added 0.07 points (0.00 to 0.19), more than the limit set in advance, because one
  model really did rank some cases backwards. So the curve is left free.
- It corrects average odds. It does not check calibration inside subgroups of people.
- UCI Adult is a historical benchmark with known social limits. Nothing here is a system for decisions about people's income.

## Data and licences

- [CalArena](https://huggingface.co/datasets/probkit/CalArena) predictions, CC BY 4.0 ([paper](https://arxiv.org/abs/2605.30188)). `bench/results` holds scores only.
- City records: Chicago, Austin, New York, San Francisco, Dallas, Norfolk, Los Angeles, Kansas City, Sonoma County and Montgomery County open data portals, each under its own terms. Only scores are stored here.
- Methods: [structured scaling](https://arxiv.org/abs/2511.03685), [beta calibration](https://proceedings.mlr.press/v54/kull17a.html), [Venn-Abers](https://arxiv.org/abs/1511.00213), [temperature scaling](https://proceedings.mlr.press/v70/guo17a.html).

## License

MIT, see [LICENSE](LICENSE).
