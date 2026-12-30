# Plan, written before the final test

Committed before any final prediction or label was read.

## Baseline

The old headline was a 91.6% cut in binned calibration error for Gaussian naive Bayes on UCI Adult.
`node --test tests/app.test.js` reproduces it (0.1369 to 0.0115, 9,752 cases).
It is an easy target: that model starts badly wrong, the fix had 9,754 labels, and it was one dataset.
The old site offered isotonic regression (the headline) and temperature scaling.

## The question that matters to a user

"I have a model and a few hundred labelled cases. Should I adjust its odds, and how?"
On the development data the usual fixes often made good models worse at that size.

## The method (frozen in this commit, `trueodds.py`)

Anchored calibration. Start from the model's own log odds, add a correction with a prior centred on
"no change", fit it at several strengths with and without bends, and average the fits by Laplace evidence.
All settings were chosen on the development part only. They sit on a flat region.

## Data

[CalArena](https://huggingface.co/datasets/probkit/CalArena) (CC BY 4.0): saved predictions of other
people's models, with calibration and test parts. Eligible: at least 1,000 calibration cases, 500 test
cases, at most 26 classes. `bench/data.py` makes the split from names and sizes alone.

- Development: 24 dataset families, 208 (dataset, model) tasks, classical models from TabRepo.
- Final: 67 other families, 716 tasks. They include 11 modern tabular models (TabPFN, TabICL, TabM and
  others) and deep vision networks. None of those model types is in the development part.
- Known beforehand: the CalArena paper and README, which publish average rankings of existing methods on
  the full calibration sets. They say quadratic scaling (two classes) and structured matrix scaling
  (more classes) are strongest. Both are included as rivals.

## Primary measure

Brier score, squared error summed over classes, times 1,000. Lower is better. For any mix of false alarm
and miss costs, average decision cost is proportional to it.
Per dataset family: mean over its models, over 3 random calibration draws, and over 100, 300 and 1,000
labels. The number is the mean over families. The interval comes from 10,000 resamples of families.

**Win:** the 95% interval of (anchored minus rival) is below zero against each of: isotonic (the old
headline method), temperature scaling, doing nothing, and the cautious picker (five-fold choice among five
methods that keeps the raw odds unless the lead exceeds one standard error). The last one was the
strongest rival on development. I report every other rival too, including any that wins.

Secondary: share of fits that make the model worse, and worse by more than 1 point; log loss; debiased
calibration error; all calibration cases (up to 10,000); each source on its own; each part removed.

## Drift test

`bench/shift.py`: ten city record sets for the final test, three other sets for development. A model is
trained on months 0 to 17 and calibrated on 18 to 23. Three years after the start there are 100, 300 or
1,000 fresh labels (months 39 to 41). The test is months 44 to 49. Outcomes recorded too late to be known
are dropped. Measure: the same Brier points, mean over sources, interval over sources.
Method: fit on the old labels, then fit again on the fresh ones starting from that result ("chained").
Win: interval below zero against the best of keeping the old correction, refitting on fresh labels
(temperature, beta) and pooling old and fresh labels. With ten sources this may not be reached.

## Rules

One final run. A change to the method after it needs new data and a note here. No paid model calls.

## After the final run

- The method did not change. The win condition was met against all four named rivals (README has the table).
- Structured vector scaling, above two classes, is not clearly beaten. On four vision datasets it is better.
- Drift: the win condition was not met. The lead over beta calibration refitted on fresh labels is 1.29 points
  (-0.79 to 3.50).
- Drift, one fix: the first run gave no scores for Chicago crashes. The label looked for "injury", which also
  matches "NO INJURY / DRIVE AWAY", so every case was positive. The label now looks for "injury and". The other
  nine sources gave identical scores before and after, and the method was not touched. With nine sources the
  lead was 1.22 (-1.04 to 3.68).
