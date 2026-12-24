# TrueOdds

A model can rank cases well and still give poor odds. TrueOdds checks four classifiers against observed outcomes and recalibrates their probabilities in the browser.
For Gaussian naive Bayes, isotonic regression cut expected calibration error by **91.6%**, from **0.1369** to **0.0115** on **9,752** held-out cases.
That model had the largest starting error. This result uses one UCI Adult split and 10 equal-width bins.

## The problem

Classification accuracy does not say whether a predicted probability can support a threshold,
expected-value calculation, or triage rule. A model can rank cases well and still hand out
probabilities that are systematically too confident or too timid. TrueOdds separates ranking
quality from probability quality: four models are fit offline on UCI Adult, their calibration and
test probabilities are committed as data, and every recalibrator and metric is then computed in
vanilla JavaScript. The result shows what calibration changes, what it leaves alone, and when
post-hoc calibration can make a model worse.

## How it works

- `scripts/build_data.py` downloads UCI Adult, separates training, calibration and test rows,
  and trains four scikit-learn classifiers. It saves labels, probabilities and dataset metadata
  in `data/adult.json`. Raw demographic features stay out of the browser.
- The page fetches that one same-origin JSON file and does the rest with no backend: reliability
  diagrams, ECE/MCE, Brier with the Murphy decomposition, log loss, and rank AUC, for the raw
  probabilities and for two recalibrators.
- Temperature scaling and isotonic regression (PAVA) are fit live, in the browser, on the
  calibration split only, then applied to the test split. Neither recalibrator, nor the original
  model, ever sees test labels while fitting.
- The cost panel sets a threshold from the costs of false positives and false negatives.
  It applies that threshold to each set of probabilities and reports observed cost per 100 cases.

## Method

- **Reliability diagram:** each point compares the mean issued probability in a bin with its
  observed positive rate. The histogram and table show the counts. Quantile bins aim for equal counts.
  Tied scores stay in the bin of their first rank, so some bins can be larger or empty.
- **ECE and MCE:** `ECE = sum_m |B_m| / n * |acc(B_m) - conf(B_m)|`. MCE is the largest absolute
  bin gap. Both depend on the binning rule, bin count, and sample size. The interface exposes these
  choices because legacy binned ECE is a biased estimator and can change model comparisons.
- **Brier score:** `BS = n^-1 sum_i (p_i - y_i)^2`.
- **Murphy decomposition:** `BS = REL - RES + UNC`, where reliability measures forecast-event
  disagreement, resolution measures separation between event-rate groups, and
  `UNC = y_bar(1 - y_bar)`. The browser groups identical issued forecast values, rather than the
  display bins. Tests check that the reconstruction error stays below `1e-12` for all 12 rows.
- **Log loss:** mean binary negative log likelihood after clipping only for numerical safety.
- **AUC:** computed from average ranks with tie handling and no library. Temperature scaling
  preserved the ranking here. Isotonic regression can create ties and change AUC.
- **Temperature scaling:** `p_T = sigmoid(logit(p) / T)`. One positive scalar is selected by
  minimizing calibration-split NLL with a bounded ternary search over `T in [0.05, 20]`.
- **Isotonic regression:** a pool-adjacent-violators algorithm sorts calibration probabilities and
  repeatedly merges adjacent blocks whose fitted event rates decrease. The resulting step function
  is applied to test probabilities.
- **Decision threshold:** with false-positive cost `C_FP` and false-negative cost `C_FN`, predict
  positive when `p >= C_FP / (C_FP + C_FN)`. The page reports probability-implied expected cost
  and observed held-out cost per 100 cases.

The implementation follows [Guo et al. (2017)](https://proceedings.mlr.press/v70/guo17a.html) for
single-parameter temperature scaling,
[Niculescu-Mizil and Caruana (2005)](https://icml.cc/Conferences/2005/proceedings/papers/079_GoodProbabilities_NiculescuMizilCaruana.pdf)
for independent calibration data and the flexibility versus overfitting tradeoff of isotonic
regression, and [Murphy (1973)](https://doi.org/10.1175/1520-0450%281973%29012%3C0595%3AANVPOT%3E2.0.CO%3B2)
for the Brier partition. See the
[scikit-learn calibration guide](https://scikit-learn.org/stable/modules/calibration.html) for
separate fitting data and [Roelofs et al. (2022)](https://arxiv.org/abs/2012.08668) for bias in binned estimates.

## Data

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

## Results

The table uses 10 equal-width bins. Raw is the original model output, Temp is temperature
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

## Reproduce

Check the browser math, all table rows and the paired predictions with Node.js 24.
These commands use the committed data and run offline.

```bash
node app.js && node --test tests/app.test.js
```

To run the Python checks, use Python 3.13 with the pinned packages.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -B -m unittest discover -s tests
```

Run `python scripts/build_data.py` separately to download UCI Adult, retrain the models
and replace `data/adult.json`. Library versions can affect the rounded predictions.
CI checks the saved results and split logic. It does not download UCI or retrain models.

Serve the static site:

```bash
python3 -m http.server 8080
```

Open `http://localhost:8080`. Add `?selftest=1` to run the browser assertions and print a pass/fail
summary in the console.

## Security

TrueOdds has no backend, database, model API, LLM, or BYOK mode. The page fetches one committed
same-origin JSON artifact and performs all analysis locally. It does not collect user data, use
storage, load CDN scripts, or send analytics.

## Limitations

- This is one fixed split of one dataset. Variation across seeds and populations is unmeasured.
- ECE and MCE are bin-dependent estimators. Small bins have high variance, and this project does
  not add confidence intervals or debiased ECE.
- Calibration learned on one population can fail after covariate, label, or concept shift.
- Isotonic regression can overfit a small calibration set and can reduce ranking resolution by
  introducing tied probabilities, which is why its AUC in the results table above moves slightly
  even though it never sees test labels.
- Four-decimal export is sufficient for this demonstration but is not appropriate when decisions
  depend on finer probability differences.
- UCI Adult is a historical benchmark with documented social and demographic limitations. These
  models are a calibration study, not a system for income or employment decisions.

## License

MIT, see [LICENSE](LICENSE).
