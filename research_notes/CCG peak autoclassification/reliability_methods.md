# Reliability methods for ~99% autoclassification with one expert's rule-based labels

## (a) Selective classification / abstention: measuring and guaranteeing ≥99% precision on the accepted subset

### Takeaway
The honest way to claim "99% on what it auto-decides" is a risk-controlled reject threshold. Pick the confidence cutoff on a held-out calibration set so that a binomial upper confidence bound on selective error is ≤1% (SGR, or Learn-then-Test). Then report coverage, the fraction auto-decided, as the free quantity. Published deep-learning results at strict risk targets reach about 60% coverage. In medical triage, AI typically auto-decides 50–60% of cases.

### Cited Findings
- SGR (Selection with Guaranteed Risk, Geifman & El-Yaniv, NeurIPS 2017) takes a trained network and a user-specified target risk. It binary-searches confidence thresholds so that selective risk stays below the target with high probability (uniform-convergence bound, Thm 3.2). Confidence functions tested: softmax response and MC-dropout. — [Geifman & El-Yaniv 2017, arXiv 1705.08500](https://arxiv.org/abs/1705.08500); [NeurIPS PDF](https://papers.NeurIPS.cc/paper_files/paper/2017/file/4a8423d5e91fda00bb7e46540e2b0cf1-Paper.pdf)
- Headline SGR number: 2% top-5 error on ImageNet guaranteed with probability 99.9% at almost 60% coverage. — [arXiv 1705.08500](https://arxiv.org/abs/1705.08500)
- Angelopoulos & Bates, Sec. 5.5 "Selective classification": the goal is P(Ŷ = Y | confidence ≥ λ̂) ≥ 1−α. Plain conformal risk control does not apply because selective accuracy is not monotone in λ. Procedure: compute the empirical selective error on calibration data above each λ, take a binomial upper confidence bound at level δ, and set λ̂ just above the last λ where the bound exceeds α. Proposition 4 guarantees it holds with probability 1−δ under i.i.d. data. — [Gentle Intro to Conformal Prediction, arXiv 2107.07511v6](https://arxiv.org/html/2107.07511v6)
- Learn then Test (LTT) frames each threshold λ as a null hypothesis "R(λ) > α". Each λ gets a p-value from a concentration bound: Hoeffding exp(−2n(α−R̂)₊²), or the tighter Hoeffding–Bentkus. FWER control comes from Bonferroni (p ≤ δ/|Λ|) or fixed-sequence testing. Thm A.1: with probability ≥1−δ, every selected λ has risk ≤ α. — [arXiv 2107.07511v6, App. A](https://arxiv.org/html/2107.07511v6); [Learn then Test, arXiv 2110.01052](https://arxiv.org/abs/2110.01052)
- LTT is model-agnostic, needs no refitting, and gives finite-sample guarantees for any distribution. Listed uses include FDR control in multi-label classification and joint type-1 error control. — [arXiv 2110.01052](https://arxiv.org/abs/2110.01052)
- Conformal risk control picks λ̂ = inf{λ : R̂(λ) ≤ α − (B−α)/n}. Example: B=1, α=0.1, n=1000 gives an empirical target of 0.0991. — [arXiv 2107.07511v6, Sec. 4.3](https://arxiv.org/html/2107.07511v6)
- Class-conditional conformal calibrates each class separately, with quantile level ⌈(n_k+1)(1−α)⌉/n_k, to get P(Y∈C(X) | Y=y) ≥ 1−α for every class y. This is the Mondrian special case with category = label. — [arXiv 2107.07511v6, Sec. 4.2](https://arxiv.org/html/2107.07511v6)
- Python library `crepes` (Boström): `WrapClassifier` with `calibrate(..., class_cond=True)` gives class-conditional (Mondrian) conformal classifiers. Arbitrary Mondrian categories can be passed via `bins` or an `mc` function, as long as they use only information available at test time. The `oob=True` calibration lacks the formal validity guarantee. — [crepes docs](https://crepes.readthedocs.io/en/stable/crepes.html); [crepes PyPI](https://pypi.org/project/crepes/)
- Calibration-set size: about n≈1000 is recommended. At α=0.1, realized coverage is then typically 0.88–0.92. Coverage conditional on the calibration set follows Beta(n+1−l, l) with l=⌊(n+1)α⌋, and concentrates at O(n^-1/2). For δ=0.1, α=0.1, the n needed for coverage slack ε is: ε=0.05 → 102, ε=0.01 → 2491, ε=0.005 → 9812. — [arXiv 2107.07511v6, Sec. 3.2, Table 1](https://arxiv.org/html/2107.07511v6)
- Typical medical deferral coverage figures:
  - Dembrower et al. (Lancet Digit Health 2020, retrospective simulation, 7,364 women, 547 cancers, Lunit AI). Leaving the 60%, 70%, or 80% lowest-score exams unread by radiologists would have missed 0%, 0.3%, or 2.6% of cancers. — [Lunit publication page](https://lunit.io/en/publications/effect-of-artificial-intelligence-based-triaging-of-breast-cancer-screening-mammograms-on-cancer-detection-and-radiologist-workload-a-retrospective-simulation-study); [AuntMinnie](https://www.auntminnie.com/clinical-news/womens-imaging/breast/article/15626631/ai-software-can-cut-screening-mammography-workload)
  - Leibig et al. (Lancet Digit Health 2022, Vara-funded, retrospective). Standalone AI was below radiologists (sens 84.6%, spec 91.3% external). With decision referral, where AI decides only confident cases and the rest go to the radiologist, sensitivity rose 2.6 pp and specificity 1.0 pp over radiologists alone, at 63.0% triaging. — [Health Imaging summary](https://healthimaging.com/topics/medical-imaging/womens-imaging/airadiologist-combo-improves-breast-cancer-detection); [Vara decision-referral page](https://vara.ai/publications/decision-referral)
  - PRAIM (Nature Medicine 2025, observational, 12 German screening units). "Normal triaging" tagged about 60% of exams as highly unsuspicious. A "safety net" fired on about 1.5% of exams. The detection rate was 17.6% higher than in controls. — [Inside Precision Medicine](https://www.insideprecisionmedicine.com/?p=192665); [AuntMinnie Europe](https://www.auntminnieeurope.com/clinical-news/womens-imaging/news/15834074/vara-nets-ce-certification-for-autonomous-breast-screening-ai-triage)
  - Google "selective deferral" (CoDoC, Nature Medicine 2023) learns when to trust the AI and when to defer. The combined system beat either the AI or the clinician alone on both sensitivity and specificity. — [Google Research pub page](https://research.google/pubs/enhancing-diagnostic-accuracy-of-medical-ai-systems-via-selective-deferral-to-clinicians/)

### Inferences
- Recipe for the CCG case:
  1. Train on folds grouped by session or animal.
  2. Get out-of-fold probabilities.
  3. Hold out a calibration split, also grouped.
  4. Run the Angelopoulos–Bates Sec. 5.5 binomial-bound threshold search with α=0.01, δ=0.05, separately per class: "accept as connection" and "accept as no-connection" each need their own ≥99% precision.
  5. Report coverage per class, plus the risk-coverage curve (selective error vs fraction accepted).
- Two thresholds (accept-positive, accept-negative) with a middle defer band is the natural form for a binary peak/no-peak decision. The precision constraint applies inside each accepted region.
- Given the mammography numbers, a plausible target is auto-deciding the large majority of obvious negatives (flat CCGs) and a smaller share of positives. The defer band should hold the borderline-peak cases.

### Gaps
- I did not verify the exact CoDoC numbers (datasets, workload reduction); search returned only the abstract-level page.
- SelectiveNet (Geifman & El-Yaniv 2019, an integrated reject head) was not fetched, so no verified numbers.
- I found no published coverage figures specifically for CCG or monosynaptic-connection autoclassification at a 99% precision target.

## (b) Calibration and per-class threshold selection under imbalance

### Takeaway
Temperature scaling, a single parameter fitted on held-out data, is the standard first fix for overconfident neural networks. For tree or boosting models, isotonic or Platt scaling on out-of-fold scores is the analogue. Under class imbalance, thresholds should be set per class with class-conditional (Mondrian) calibration, not with a global cutoff.

### Cited Findings
- Modern deep networks are poorly calibrated, unlike those from about a decade earlier. Depth, width, weight decay, and BatchNorm all affect calibration. Temperature scaling, a single-parameter variant of Platt scaling, was the most effective post-hoc fix on most datasets tested. — [Guo et al., ICML 2017, PMLR 70:1321–1330](https://proceedings.mlr.press/v70/guo17a); [arXiv 1706.04599](https://arxiv.org/abs/1706.04599v1)
- Class-conditional conformal gives per-class coverage guarantees by calibrating within each class (quantile per n_k). This is the standard remedy when a global threshold would let the minority class have worse error. — [arXiv 2107.07511v6, Sec. 4.2](https://arxiv.org/html/2107.07511v6)
- `crepes` exposes `class_cond=True` for exactly this. — [crepes docs](https://crepes.readthedocs.io/en/stable/crepes.html)

### Inferences
- Calibration (temperature, isotonic) affects how readable the scores are. It does not change the ranking, so it does not change the risk-coverage curve. The binomial-bound threshold step is what certifies 99%, and it works on any monotone score, calibrated or not.
- Minority-class sample size is the bottleneck. Per-class certification needs ~300–800 calibration examples *in that class's accepted region* (see section e).

### Gaps
- I did not retrieve the specific ECE tables from Guo et al., or comparisons of isotonic vs temperature scaling on small tabular datasets.

## (c) Label noise, inconsistent expert labels, and the human ceiling

### Takeaway
Label errors in the evaluation set cap measurable precision. If ~2% of test labels are wrong, a perfect model scores ~98% against them, so a 99% claim is unverifiable. The practical workflow:
1. Compute out-of-fold probabilities.
2. Run cleanlab's `find_label_issues` to rank suspect labels.
3. Have the expert re-adjudicate those labels blind.
4. Measure intra-rater test–retest agreement on a random re-labeled subset to estimate the ceiling.

### Cited Findings
- Confident learning (Northcutt, Jiang, Chuang, JAIR 70:1373–1411, 2021) assumes class-conditional noise and directly estimates the joint distribution of given vs true labels. It works by pruning, counting with probabilistic thresholds, and ranking, and is provably consistent. It is implemented in `cleanlab`. — [JAIR](https://www.jair.org/index.php/jair/article/view/12125); [arXiv 1911.00068](https://arxiv.org/abs/1911.00068v4)
- `cleanlab.filter.find_label_issues(labels, pred_probs, filter_by=..., return_indices_ranked_by=...)`:
  - `pred_probs` should be out-of-sample, e.g. from cross-validation.
  - `filter_by` options: `prune_by_noise_rate` (default), `prune_by_class`, `both`, `confident_learning`, `predicted_neq_given`.
  - Ranking options: `self_confidence`, `normalized_margin`, `confidence_weighted_entropy`.
  — [cleanlab filter docs](https://docs.cleanlab.ai/stable/cleanlab/filter.html)
- Northcutt, Athalye & Mueller (NeurIPS 2021 Datasets track) found ≥3.3% average label errors across 10 benchmark test sets, and 2,916 errors (6%) in the ImageNet validation set. About 51% of CL-flagged candidates were confirmed as errors by human review. Model rankings flip with modest label noise: ResNet-18 beats ResNet-50 if mislabeled-test prevalence rises by just 6%. — [arXiv 2103.14749](https://arxiv.org/abs/2103.14749)
- A medical-imaging tutorial says human-read labels cap model performance through intra- and inter-reader variability. It suggests matching inter-reader agreement as a reasonable stopping point, and notes AUC 1.0 is unlikely unless the task is trivial. — [arXiv 2208.00766](https://arxiv.org/pdf/2208.00766)
- Counterpoint: inter-annotator agreement is not a strict ceiling. Boguslav & Cohen (2017), as cited by Richie et al. (BioNLP 2022), showed many ML systems exceed it. — [ACL Anthology, Richie](https://aclanthology.org/people/russell-richie/unverified/)
- Rater disagreement can be pervasive. In LIDC-IDRI lung CT, 2,532 (96.2%) of lesions with ≥1 finding had some rater disagreement on malignancy. — [arXiv 1907.12915](https://arxiv.org/pdf/1907.12915)

### Inferences
- With a single expert there is no inter-rater ceiling, so measure intra-rater agreement instead:
  1. Draw a random, stratified sample of ~200–300 previously labeled CCGs.
  2. Re-present them to the expert blind, in shuffled order, at least days later.
  3. Compute agreement and Cohen's κ per class.
  The disagreement rate approximates the label-noise floor. It is probably concentrated in borderline cases, which the reject band should absorb.
- Because a fixed visual rule set generates the labels, much of the "noise" may be rule-application inconsistency rather than ambiguity. Cleanlab-flagged cases where the label contradicts the rule-derived features are prime re-adjudication targets.
- Certify on an adjudicated evaluation set (expert re-reviews disagreements), never on raw first-pass labels. Training can tolerate some noise; certification cannot.

### Gaps
- I found no published test–retest (intra-rater) reliability figures for manual monosynaptic CCG labeling.

## (d) Active learning to label informative ambiguous examples efficiently

### Takeaway
Uncertainty sampling, which targets examples near the decision boundary, helps only once a decent model exists. At very low budgets, typicality or coverage methods (TypiClust, ProbCover) or plain random sampling do as well or better. For this project, use a hybrid. Seed with stratified or typical examples. Then spend the expert's time on cases inside or near the defer band, and on cleanlab-flagged likely errors.

### Cited Findings
- Hacohen, Dekel & Weinshall (ICML 2022, "Active Learning on a Budget"): typical examples are best at low budgets and atypical or uncertain ones at high budgets. TypiClust outperforms other strategies in the low-budget regime. — [arXiv 2202.02794](https://arxiv.org/pdf/2202.02794v1)
- Yehuda et al. (NeurIPS 2022, ProbCover) argue that uncertainty sampling is inherently unsuited to the low-budget regime, which explains the "cold start" problem. — [NeurIPS 2022 PDF](https://proceedings.nips.cc/paper_files/paper/2022/file/8c64bc3f7796d31caa7c3e6b969bf7da-Paper-Conference.pdf)
- Almost all popular active-learning algorithms fail to beat random sampling when the acquisition quota is under 1% of the unlabeled pool. Below 0.2% (under 100 points for CIFAR-10), none reliably beat random. — [Direct Acquisition Optimization, arXiv 2402.06045](https://arxiv.org/pdf/2402.06045)

### Inferences
- Labeling the defer band directly serves the objective. Each newly labeled borderline case either sharpens the boundary or, if truly ambiguous, confirms the case should stay deferred.
- Always keep a random-sample slice in each labeling round. The certification set must be a random sample of the accepted region, not of the actively chosen cases, which are biased toward hard examples.

### Gaps
- I did not find active-learning studies specific to CCG, spike-sorting curation, or other small neuroscience tabular datasets.

## (e) Encoding fixed expert visual rules: features, monotone constraints, EBMs, weak supervision

### Takeaway
Because the expert follows explicit rules (peak height vs baseline, latency 0.8–3 ms, width, spike count, shoulders/dips), the strongest approach is usually to compute those quantities as features. Then:
- Fit gradient boosting with monotone constraints, so a bigger peak never lowers P(connection), or an EBM whose per-feature shape functions can be compared against the rules.
- Optionally, encode the rules as Snorkel labeling functions to pre-label unlabeled pairs.

### Cited Findings
- LightGBM:
  - `monotone_constraints` takes a list of {−1, 0, 1}, one per feature, in feature order.
  - `monotone_constraints_method` is one of `basic` (default; no slowdown but over-constrains), `intermediate` (much less constraining), or `advanced` (even less).
  - `monotone_penalty` (default 0.0) forbids monotone splits in the first X tree levels.
  — [LightGBM v4.4 Parameters](https://lightgbm.readthedocs.io/en/v4.4.0/Parameters.html)
- XGBoost supports the same constraint as a tuple-like string, e.g. "(1,0,-1)", where 1 means increasing, 0 none, and −1 decreasing. — [XGBoost monotonic tutorial](https://xgboost.readthedocs.io/en/release_0.80/tutorials/monotonic.html); [ethen8181 notebook](https://nbviewer.org/github/ethen8181/machine-learning/blob/master/trees/monotonic.ipynb)
- An improved split method for monotone trees was proposed and compared against LightGBM's original constraint implementation. — [arXiv 2011.00986](https://ar5iv.labs.arxiv.org/html/2011.00986)
- EBM (Explainable Boosting Machine, InterpretML, Nori, Jenkins, Koch & Caruana 2019) is a glassbox GAM with pairwise interactions, described as comparable in accuracy to random forests and boosted trees. The README's own AUROC vs XGBoost:
  - Adult 0.928 vs 0.922
  - Heart 0.916 vs 0.870
  - Breast cancer 0.995 vs 0.995
  - Credit fraud 0.975 vs 0.981
  - Telecom churn 0.851 vs 0.850
  These are self-reported, on five datasets. — [arXiv 1909.09223](https://arxiv.org/pdf/1909.09223); [InterpretML README](https://github.com/interpretml/interpret/blob/b4a3181a9618c39b745081133863f1704b72eac8/README.md)
- Snorkel (Ratner et al., VLDB 2017): users write labeling functions, heuristics with unknown accuracies and correlations, and a generative label model denoises them without ground truth. Reported results:
  - 132% average improvement over prior heuristic approaches
  - within 3.60% of models trained on large hand-curated sets
  - in a user study, experts built models 2.8× faster with 45.5% better performance than after 7 hours of hand labeling
  — [arXiv 1711.10160](https://alphaxiv.org/abs/1711.10160); [Stanford DAWN](https://dawn.cs.stanford.edu/publications/snorkel/snorkel-rapid-training-data-creation-weak-supervision)

### Inferences
- Suggested monotone directions:
  - Peak z-score or height above jittered baseline: +1
  - Peak p-value: −1
  - Latency distance outside the 0.8–3 ms window: −1
  - Spike counts (evidence strength): +1 for confidence
  - Width: unconstrained, or a hinge feature for "too wide" (common-input broad peaks)
- Monotone constraints keep auto-accept decisions consistent with the rules. A pair that looks "more like a connection" on every rule axis can never be auto-rejected while a weaker one is accepted.
- EBM shape plots double as an audit. If the learned latency function does not drop outside 0.8–3 ms, either the labels or the features disagree with the stated rule. That is a label-noise or rule-drift signal.
- Snorkel adds most value with many unlabeled pairs and few labels. With one consistent expert and thousands of labels, rules as features plus supervised boosting is simpler and usually sufficient.
- Hard rule vetoes (e.g. "never auto-accept if peak latency < 0.5 ms") can sit outside the model as deterministic pre-filters that force deferral. They need no learning.

### Gaps
- I found no published head-to-head of monotone GBM vs EBM vs CNN-on-raw-CCG for monosynaptic connection detection.
- I did not verify Snorkel's current maintained library status (the open-source `snorkel` package vs the commercial Snorkel Flow).

## (f) Evaluation design: grouped CV, metrics, sample size to certify 99%

### Takeaway
Split by session or animal, never by pair. Pairs from the same session share neurons, recording quality, and drift, so random splits leak. Report precision at fixed coverage (equivalently, coverage at ≥99% precision) with a one-sided Clopper–Pearson lower bound. To certify 99% at 95% confidence you need at least 299 accepted, correctly labeled evaluation cases with zero errors, or 473 with one error. Realistically you need ~2,000–3,000 accepted cases per class if the true error is near 0.5%.

### Cited Findings
- Kapoor & Narayanan (Patterns 2023) found data leakage affecting 294 papers across 17 fields, sometimes producing very overoptimistic conclusions. The arXiv v1 said 329 papers. They give an 8-type leakage taxonomy and "model info sheets". In their civil-war case study, ML's advantage over older methods vanished after leakage was fixed. — [Kapoor & Narayanan, PMC10499856](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10499856/); [arXiv 2207.07048](https://arxiv.org/abs/2207.07048v1)
- Rule of three (Hanley & Lippman-Hand, JAMA 1983, "If nothing goes wrong, is everything all right?"): with 0 events in n trials, the 95% upper bound on the event rate is about 3/n, a good approximation for n > 30. Use exact methods with fewer than 6 events. — [Rule of three (Wikipedia)](https://en.wikipedia.org/wiki/Rule_of_three_(statistics)); [JAMA abstract](https://jamanetwork.com/journals/jama/article-abstract/389714)
- The Beta or binomial distribution of realized coverage, and how n scales with tolerance (n≈2,491 for ±1% slack at δ=0.1), set the calibration-set size. — [arXiv 2107.07511v6, Table 1](https://arxiv.org/html/2107.07511v6)
- Test-set label errors alone can reorder models. — [arXiv 2103.14749](https://arxiv.org/abs/2103.14749)

### Computed figures
These are my computations: exact one-sided 95% Clopper–Pearson lower bound, `scipy.stats.beta.ppf(0.05, n−k, k+1)`.
- Minimum accepted-and-labeled n so that the 95% lower bound on precision is ≥ 0.99:

  | Errors observed | Minimum n |
  |---|---|
  | 0 | 299 |
  | 1 | 473 |
  | 2 | 628 |
  | 3 | 773 |

- Observed 99.0% gives a lower bound well below 99%:

  | n (errors) | 95% lower bound |
  |---|---|
  | 500 (5) | 97.9% |
  | 1000 (10) | 98.3% |
  | 2000 (10), i.e. observed 99.5% | 99.15% |

- Probability of successfully certifying ≥99% (95% lower bound) when true precision is 99.5%:

  | n | P(certify) |
  |---|---|
  | 500 | 0.29 |
  | 1000 | 0.44 |
  | 2000 | 0.79 |
  | 3000 | 0.92 |
  | 5000 | 0.99 |

- The same probability when true precision is 99.7%:

  | n | P(certify) |
  |---|---|
  | 1000 | 0.82 |
  | 2000 | 0.99 |

### Inferences
- Use `sklearn.model_selection.GroupKFold` or `StratifiedGroupKFold` with groups = session, or animal when there are enough animals. Do not tune thresholds on the evaluation sessions. Keep three grouped splits: train, threshold calibration, final certification.
- Metrics to report:
  - The risk-coverage curve
  - Coverage at ≥99% precision per class, with Clopper–Pearson bounds
  - PR-AUC for the positive (connection) class
  - Error rate on deferred vs accepted cases
  - Per-session spread, to show it is not one easy session carrying the average
- Certification sets must be random samples of the cases the model would accept, labeled or adjudicated by the expert, not the active-learning-chosen cases.
- To actually reach 99%, the model's true selective error must sit comfortably below 1% (around 0.3–0.5%). With a few thousand certification cases per class, margin is needed for the bound to clear 99%.

### Gaps
- The `GroupKFold` and `StratifiedGroupKFold` recommendations rely on standard scikit-learn APIs; I did not fetch the docs in this session.
- I found no source quantifying session-level leakage specifically for CCG or connectivity classifiers.
