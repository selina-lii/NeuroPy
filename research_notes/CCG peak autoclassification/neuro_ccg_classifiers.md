# Neuroscience CCG Monosynaptic-Connection Classifiers: Methods, Accuracy, Inputs, Code, Limits

Scope note: 27 tool calls, focused on primary sources (PMC full texts, bioRxiv full texts, GitHub source). Two premises in the brief were not confirmed. (1) Spivak et al. 2022 is a CCG **deconvolution** method, not deep learning. (2) I found no 2023–2026 transformer or foundation-model CCG classifier. The DL methods found are all small CNNs or MLPs (CoNNECT 2021, Dyad 2025, OmniConn/ConnCNN 2026, eANN 2024).

## Q1. Which methods exist and how do they work?

### Takeaway
Methods fall into four families. (a) Classical baseline-and-test: a CCG is compared against a slow baseline from a hollow-Gaussian convolution (Stark & Abeles 2009, used by English 2017 and CellExplorer) or from jitter (Jia 2022, Platkiewicz 2021). (b) Model-based decomposition: GLMCC, ExGLM (Ren 2020), ShinGLMCC, Spivak deconvolution. (c) Supervised NNs on CCGs: CoNNECT, Dyad, ConnCNN/OmniConn. (d) Ensembles of method scores (eANN). Dyad (2025) is the one closest to your use case: a CNN trained on **real, hand-curated, high-resolution (0.1 ms) CCGs**.

### Cited Findings
**Stark & Abeles 2009 / English et al. 2017 convolution baseline (Buzsáki lab)**
- English et al. 2017 (Neuron 96:505–520) estimated slow co-modulation by convolving the observed CCG with a partially hollow Gaussian (SD 10 ms, 60% hollow fraction). Significance comes from Poisson tests with continuity correction, giving P_fast and P_causal. Spike transmission is measured at 0.8–2.8 ms lag and compared against an anticausal window from −2 to 0 ms. Validation analyses used 0.4 ms bins, and 0.1 ms CCGs appear only as illustrations — [English et al. 2017, PMC5659748](https://pmc.ncbi.nlm.nih.gov/articles/PMC5659748)
- For spontaneous spikes, a pair needed P_fast < 0.001, and P_causal was thresholded at an optimal value of 0.0026. Spike transmission probability = excess counts above baseline in the 0.8–2.8 ms bins, divided by the number of presynaptic spikes — [English et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5659748)
- Original reference: Stark & Abeles, "Unbiased estimation of precise temporal correlations between spike trains" (J Neurosci Methods 2009) — [Haifa CRIS record](https://cris.haifa.ac.il/en/publications/unbiased-estimation-of-precise-temporal-correlations-between-spik/)

**CellExplorer (Petersen et al. 2021, Neuron), `ce_MonoSynConvClick.m`**
- Defaults: binSize 0.4 ms, duration 120 ms, conv_w 10 ms, alpha 0.001. The post-spike window is 0.8–4 ms (sigWindow = 4 ms) and the pre-spike window is 3.2 ms. Bounds are Poisson quantiles with a Bonferroni factor of nBonf = 2·sigWindow/binSize (= 20). Inhibitory troughs are tested only if `includeInhibitoryConnections` is set (default false). For same-shank pairs the center bin is NaN'd. TruePositive/FalsePositive rates are looked up from `ce_ProbSynMat.mat`, keyed on the causal p-value and citing English 2017 — [CellExplorer source](https://github.com/petersenpeter/CellExplorer/blob/master/calc_CellMetrics/ce_MonoSynConvClick.m)
- CellExplorer detects putative monosynaptic connections and supports curation within the framework. I did not find a docs page describing the manual-curation GUI steps. The monosynaptic docs URL I tried returned 404 — [CellExplorer GitHub mirror](https://github.com/mwawra/CellExplorer); [KU record](https://researchprofiles.ku.dk/da/publications/cellexplorer-a-framework-for-visualizing-and-characterizing-singl/)

**GLMCC (Kobayashi et al. 2019, Nat Commun 10:4468)**
- Fits a GLM to the CCG: λ(t) = exp(a(t) + J12·f(t) + J21·f(−t)), with W = 50 ms and Δ = 1 ms. The kernel is f(t) = exp(−(t−d)/τ) with τ = 4 ms and delay d from 1–4 ms. Fitting is MAP with a smoothness prior on the slow term a(t), γ = 2×10⁻⁴ ms⁻¹. The CoNNECT paper uses a likelihood-ratio test at α = 10⁻⁴ — [Endo et al. 2021, PMC8187444](https://pmc.ncbi.nlm.nih.gov/articles/PMC8187444/)
- Estimates connections in PSP units and estimates the recording length needed to verify a connection. Applied to rat hippocampal data, where the inferred E/I types matched other physiological cues — [Kobayashi et al. 2019, PMC6775109](https://pmc.ncbi.nlm.nih.gov/articles/PMC6775109)
- On hippocampal CA1/EC data (Mizuseki), GLMCC's E/I characteristics "showed good agreement with those determined by experts based on spike waveforms and CCGs" — [Kobayashi & Shinomoto 2024 review](https://arxiv.org/pdf/2403.10993)
- ShinGLMCC (Tsubo & Shinomoto 2023) models the "cusp" often seen at the origin of biological CCGs, to avoid false inferences caused by it — [review](https://arxiv.org/pdf/2403.10993)

**ExGLM (Ren, Ito, Hafizi, Beggs, Stevenson 2020, bioRxiv / J Neurophysiol)**
- Extends the GLM to CCGs by splitting each into a slow background and a fast synaptic component. It pools all putative connections to estimate presynaptic type (E/I) and the latency–distance relation. Constraining type, latency, and time constants improved detection, especially for weak connections, and it beat two earlier methods in simulations. Applied to 512-electrode in vitro MEA data — [Ren et al. 2020 bioRxiv](https://www.biorxiv.org/content/10.1101/2020.02.12.944496v1.abstract); [review](https://arxiv.org/pdf/2403.10993)

**Spivak, Levi, Sloin, Someck, Stark 2022 (Communications Biology) — deconvolution, not DL**
- CCH: 1 ms bins, ±30 ms. The CCH is divided by the product of the two ACHs in the frequency domain (each ACH normalized to sum to 1), giving a deconvolved CCH (dcCCH). A slow "other inputs" component (median filter, tails, jitter, or GLMCC slow term) is then subtracted. eSTG = area of the conditional-rate curve over 0 < τ ≤ 5 ms. Motivation: burst firing distorts standard estimates — [Spivak et al. 2022, PMC9156687](https://pmc.ncbi.nlm.nih.gov/articles/PMC9156687/)

**Platkiewicz, Saccomano, McKenzie, English, Amarasingham (J Comput Neurosci 2021)**
- Isolates fine-timescale components of paired-spike interactions and attributes them to synaptic parameters. Uses in vivo juxtacellular stimulation data, where presynaptic spikes are decoupled from the network, plus biophysical models. Defines a counterfactual "synapse removed" causal effect with estimators, and maps the regimes where those estimators work — [arXiv 1909.08553](https://arxiv.org/abs/1909.08553v2); [Springer](https://link.springer.com/article/10.1007/s10827-020-00770-5); [VT news](https://neuroscience.vt.edu/latest-news/dan-english-top-journal.html)

**Jia et al. 2022 (Neuron), Allen Neuropixels**
- Uses jitter-corrected CCGs with "no selection criterion based on the CCG shape". Directional weight = difference of the CCG in 13 ms windows before vs. after zero lag. This is functional-connectivity scale, not a monosynaptic classifier. I did not confirm the significance thresholds — [Jia et al. bioRxiv 2020.08.30.272948](https://www.biorxiv.org/content/10.1101/2020.08.30.272948.full.pdf)

**CoNNECT (Endo, Kobayashi, …, Shinomoto 2021, Sci Rep)**
- Input: 100 integer counts of the CCG over [−50, 50] ms at 1 ms. Architecture: one 1-D conv (kernel 10, 5 channels, tanh), average pooling, FC 100 ReLU, then two outputs: connection probability (BCE) and PSP in mV (MSE), weighted 0.5 each. About 50k parameters, trained with Adam, 20 epochs, no dropout. Threshold θ = 0.5, chosen where MCC peaks. On real data a 0±2 ms window is removed to handle "shadowing" — [PMC8187444](https://pmc.ncbi.nlm.nih.gov/articles/PMC8187444/)

**Dyad (Fink, Muscinelli, Wang, Hogan, English, Axel, Litwin-Kumar, Schoonover 2025, bioRxiv)** — closest precedent to your plan
- CCG: 0.1 ms bins, ±20 ms. The −0.3 to +0.3 ms range is linearly interpolated to remove spike-sorting artifacts, then smoothed with a 0.5 ms boxcar. The CCG is normalized by the product of the two firing rates, with regularizer λ = 2 Hz². Network input is the ±10 ms portion, z-scored across lags — [Fink et al. 2025](https://www.biorxiv.org/content/10.1101/2025.01.16.633450.full)
- Uses separate E and I networks. Each has 2 conv layers (16 channels, kernel 9, strides 3 and 1), then FC 512–256–128 ReLU and a sigmoid readout. The conv layers tolerate latency jitter in the peak — [Fink et al. 2025](https://www.biorxiv.org/content/10.1101/2025.01.16.633450.full)
- Trained on **real recorded CCGs**: about 300 positives per type, from a derivative-based peak detector plus manual curation, with all other pairs negative. Pairs scoring above 10⁻⁴ were then manually curated on three criteria: symmetry, rise beginning before 0.5 ms, and no large fluctuations near zero (−1 to 1 ms) — [Fink et al. 2025](https://www.biorxiv.org/content/10.1101/2025.01.16.633450.full)

**ConnCNN / OmniConn (Sun, Lu, Zeng, Simha 2026, PLOS CB 22(8):e1014615)**
- Two conv blocks (conv, BN, tanh), average pool, dropout, FC, applied to raw CCGs. Variants take amplitude-normalized ("scaled") and dual inputs. A separate WeightCNN regresses synaptic weight — [Sun et al. 2026](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1014615)

**eANN ensemble (Donner, Bartram, …, Schröter 2024; bioRxiv, PLOS CB April 2024)**
- Inputs are the score and weight from 6 methods: CI (jitter-referenced coincidence index), smoothed CCG, GLMCC, TE, dSTTC, and a point-process GLM. Classifier: MLP with 2×10 ReLU units and a 3-way softmax (E/I/none) — [Donner et al. 2024](https://www.biorxiv.org/content/10.1101/2024.02.01.578336v1.full)

**Others (from the 2024 review)**
- FNCCH (Pastore 2018) subtracts a filtered mean from the CCG. TSPE (De Blasi 2019) applies image-processing edge filters to the CCG. Transfer entropy and CoTETE are information-theoretic methods — [review](https://arxiv.org/pdf/2403.10993)

### Inferences
- The English/CellExplorer pipeline already computes the same statistics as your `EranConv` (hollow-Gaussian baseline, Poisson p, causal vs. anticausal window). That makes its outputs natural hand-crafted features to feed a learned classifier.
- Dyad's design closely matches your setup: single-sample-scale bins, real hippocampal-style CCGs, manual labels, E/I split, and heavy imbalance. Its post-filter curation criteria (rise before 0.5 ms, symmetry, near-zero fluctuations) are explicit, operational versions of what "best/good/ok" labels probably encode.

### Gaps
- No confirmed Spivak DL paper. No 2023–2026 transformer/foundation CCG classifier was found in this search budget.
- GLMCC's original MCC numbers were not retrieved (the Nature page redirected to a login).
- I did not find CellExplorer's GUI curation documentation.

## Q2. Reported performance, ground truth, labeled-data size, imbalance handling

### Takeaway
No method reports ~99% accuracy against **experimental** ground truth. On real opto/juxta ground truth the best figures are:
- English 2017: about 81% TPR at 2.1% FPR.
- Dyad: zero errors up to about 47% recall, and precision above 0.99 only up to about 0.6 recall in simulation.
- In vitro patch-clamp ground truth: MCCs of 0.37–0.62.

Above 95% figures appear only in simulation (CNN accuracy 95.4%; Spivak F1 0.955).

### Cited Findings
**English 2017 — in vivo opto + juxta ground truth (CA1, mouse)**
- Juxtacellular: 18 pyramidal cells stimulated. Evoked and spontaneous transmission correlated (r = 0.79, N = 30 pairs) — [English 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5659748)
- Optogenetic: 224 light-modulated PYR and 88 INT gave 954 potential pairs (4 mice). 118 pairs showed significant peaks. Evoked vs. spontaneous transmission r = 0.85 — [English 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5659748)
- At the optimal threshold, TPR was 81.3% and FPR 2.1%. The Discussion summarizes this as about 80% TP and under 5% FP. False negatives were not quantified, and weak connections are likely missed — [English 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5659748)
- Screening yielded 1,754 monosynaptic connections from 29,964 PYR–INT pairs (about 5.9%), out of more than 400k total pairs. A GLM performed similarly to the convolution method — [English 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5659748)

**Dyad 2025 — validated on English's juxtacellular ground truth**
- Ground truth: 30 connected and 274 unconnected pairs from evoked first-spike CCGs. Spontaneous CCGs were scored to build the PR curve. Result: no errors up to about 47% recall (excitatory) — [Fink et al. 2025](https://www.biorxiv.org/content/10.1101/2025.01.16.633450.full)
- Simulated LIF (2.5% connection probability): precision above 0.99 up to recall 0.63 (E), and above 0.99 up to about 0.55 recall (I). In piriform recordings the estimated FPR was about 1.3×10⁻⁵ and 8.1×10⁻⁶ (two estimation methods), giving estimated precision of about 98%. The paper claims Dyad beats English, Das (GLM), and Endo (CoNNECT), with no numbers in the visible text — [Fink et al. 2025](https://www.biorxiv.org/content/10.1101/2025.01.16.633450.full)
- Imbalance: unconnected pairs outnumber connected ones about 1000:1. Each epoch sampled equal numbers of positives and negatives. Training: BCE loss, Adam at lr 1e-5 with weight decay 0.01, best validation checkpoint kept. Totals in piriform: E→I 1,649 of 144,056 pairs; I→E 1,162 of 144,056 — [Fink et al. 2025](https://www.biorxiv.org/content/10.1101/2025.01.16.633450.full)

**CoNNECT 2021 — simulation only**
- Trained on about 80,000 CCG pairs from a simulated 1000-neuron MAT network (400 sampled units, slow fluctuating inputs), with augmentation that rescales CCGs by ½ and ¼. No class-balancing procedure is stated. Tested on 8 datasets of 50 neurons with FPR, FNR, and macro-MCC; MCC values appear only in figures. CoNNECT and GLMCC beat CC, jitter, and ExGLM. GLMCC is more conservative (more FNs), while CoNNECT makes more FPs. GLMCC was better on HH data and CoNNECT on MAT data — [PMC8187444](https://pmc.ncbi.nlm.nih.gov/articles/PMC8187444/)
- Real monkey Utah-array data: inferred connectivity under 1% per directed pair (0.42% PF, 0.45% IT, 0.61% V1). Split-half analysis showed strong excitatory connections were detected consistently — [PMC8187444](https://pmc.ncbi.nlm.nih.gov/articles/PMC8187444/)

**Spivak 2022 — simulation ground truth; CA1 putative only**
- 1,250 point-process pairs (500 E, 500 I, 250 unconnected) plus six 100-neuron conductance networks. F1 scores:
  - GLMCC + deconvolution 0.955; GLMCC alone 0.94.
  - Median + deconvolution 0.92; median alone 0.90.
  - Networks (median): 0.89 with deconvolution vs. 0.84 without.
- FPR (median, E) was 0.002 with deconvolution and 0.0012 without. Detection used α = 0.001 — [PMC9156687](https://pmc.ncbi.nlm.nih.gov/articles/PMC9156687/)
- CA1 data: 3 mice, 1,041 PYR and 215 INT, with no opto/juxta ground truth. Of 9,030 PYR–INT pairs, 1,274 were "analysis pairs". The paper's count of 1,272 in Table 4 vs. 1,274 in the text is internally inconsistent. The 7,991 "all pairs" figure meant pairs with positive eSTG medians, not significant connections — [PMC9156687](https://pmc.ncbi.nlm.nih.gov/articles/PMC9156687/)

**eANN ensemble 2024 — in vitro patch-clamp ground truth**
- Ground truth: HD-MEA plus patch-clamp, 26 connections among 131 pairs. MCC: GLMCC 0.37, sCCG 0.49, TE 0.36, eANN 0.56 — [Donner et al. 2024](https://www.biorxiv.org/content/10.1101/2024.02.01.578336v1.full)
- Simulation (intermediate-burst regime): eANN APS 0.88 and MCC 0.81, vs. GLMCC APS 0.65. The GLMCC MCC values are reported inconsistently across the text — [Donner et al. 2024](https://www.biorxiv.org/content/10.1101/2024.02.01.578336v1.full)
- Imbalance: positives were 10% of the training set, with negatives subsampled to 90% — [Donner et al. 2024](https://www.biorxiv.org/content/10.1101/2024.02.01.578336v1.full)

**ConnCNN / OmniConn 2026**
- In-distribution synthetic: 95.38% accuracy. Cross-domain: 93.72% (4-network pooled) and 95.2% (6-network). On the same in vitro patch-clamp set (131 pairs, 26 true), MCC was 0.483 (4-network) and 0.62 (6-network), vs. eANN 0.56 and CoNNECT 0.43 — [Sun et al. 2026](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1014615)

**Base rates in real data**
- Barthó et al. 2004 found connections in 0.2% of 60,000 pairs (classical CC, rat S1/PFC) — [review](https://arxiv.org/pdf/2403.10993)

### Inferences
- Real ground-truth sets are tiny: 30 positives (juxta), 118 (opto), 26 (in vitro). Your own large hand-labeled set is likely larger than any published labeled CCG corpus. Dyad trained on only about 300 manually curated positives per type.
- Accuracy is a misleading target given 0.2–6% base rates: a classifier that always says "no" already gets above 94% accuracy. The published convention is PR curves, MCC, or "precision at recall X". To claim "99%", define it as per-class precision/recall or as agreement on an expert-consensus subset.

### Gaps
- None of these papers report inter-rater agreement between human experts labeling CCGs.
- No method reports results on multi-grade quality labels (best/good/ok); all are binary or E/I/none.

## Q3. Which features/inputs matter most?

### Takeaway
Published classifiers use a single CCG, ranging from raw counts at 1 ms ±50 ms (CoNNECT) to rate-normalized, z-scored 0.1 ms ±10 ms with the near-zero artifact removed (Dyad). Three things carry over:
- Handling the 0-lag artifact (shadowing or cusp).
- Normalizing for rate/amplitude, with a caveat: amplitude normalization trades within-domain robustness against cross-domain generalization.
- Separating slow comodulation, and burst effects (via ACG deconvolution), from the fast causal peak.

No published DL classifier feeds ACGs or waveforms directly; ACGs enter only via Spivak's deconvolution.

### Cited Findings
- Dyad: 0.1 ms bins, ±0.3 ms interpolated out, 0.5 ms boxcar smoothing, normalization by the firing-rate product, z-scored ±10 ms input. Curation keys on rise onset before 0.5 ms, symmetry, and absence of near-zero fluctuation — [Fink et al. 2025](https://www.biorxiv.org/content/10.1101/2025.01.16.633450.full)
- CoNNECT: raw 1 ms counts over ±50 ms, scale augmentation (×½, ×¼), and a 0±2 ms window excluded on real data for shadowing — [PMC8187444](https://pmc.ncbi.nlm.nih.gov/articles/PMC8187444/)
- Spike-sorting "shadowing" near zero lag is handled in CellExplorer by NaN-ing the center bin for same-shank pairs — [CellExplorer source](https://github.com/petersenpeter/CellExplorer/blob/master/calc_CellMetrics/ce_MonoSynConvClick.m)
- Burst firing inflates or deflates transmission estimates. Dividing by ACHs (deconvolution) improved F1 in simulations and raised STG estimates for bursty CA1 trains — [Spivak 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9156687/)
- Sun et al.: robust CNNs showed bipolar feature-map patterns, while weak models relied on absolute peak amplitude. Amplitude normalization improves within-domain robustness but hurts pooled and cross-domain performance. Their random forests with SHAP used peak/dip height, normalized entropy, KL divergence, and peak-to-noise ratio. A mean firing-rate shift collapsed ConnCNN to about chance (50%). E/I ratio was the main out-of-distribution failure mode — [Sun et al. 2026](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1014615)
- Ensembles of heterogeneous method scores (CI, sCCG, GLMCC, TE, dSTTC, GLMPP) beat every single method, both in vitro and in simulation — [Donner 2024](https://www.biorxiv.org/content/10.1101/2024.02.01.578336v1.full)
- Pooling across all pairs (presynaptic type, and latency vs. distance) improves weak-connection detection — [Ren 2020](https://www.biorxiv.org/content/10.1101/2020.02.12.944496v1.abstract)
- GLMCC's agreement with expert E/I labels was judged against experts using **waveforms plus CCGs** — [review](https://arxiv.org/pdf/2403.10993)

### Inferences
- A strong design for your data could include:
  - Dual-resolution CCG inputs (1 ms and single-sample), each baseline-normalized.
  - Scalar features from `EranConv` (p-values, causal-vs-anticausal comparison, peak latency, transmission probability).
  - Ref/target ACG summaries (burst index), pair distance (same shank/channel), and cell types.
  This mirrors the Ren and Donner findings that pooled or ensemble evidence helps.
- Because training and test data come from the same labs and probes, the cross-domain caveat (Sun) matters less. It still applies across regions (CA1/CA3/RSC) and across firing-rate regimes, so stratify evaluation by region and by rate.

### Gaps
- No published ablation compares 1 ms vs. sub-ms bins for classification accuracy.
- No published model adds waveforms or ACGs as direct NN inputs.

## Q4. Code and models available

### Takeaway
Public code exists for GLMCC, CoNNECT, ExGLM, Spivak deconvolution, CellExplorer convolution, OmniConn CNN, and TSPE. Dyad code is "on request" only. Licenses were not checked.

### Cited Findings
- GLMCC (Python): https://github.com/NII-Kobayashi/GLMCC. CoNNECT (Python): https://github.com/shigerushinomoto/CoNNECT, plus a web app at https://s-shinomoto.com/CONNECT. ExGLM (MATLAB): https://github.com/NaixinRen/extended-GLM-for-synapse-detection. TSPE (MATLAB): https://github.com/biomemsLAB/TSPE. CoTETE (Julia/Python): https://github.com/dpshorten/CoTETE.jl — [review Table 2](https://arxiv.org/pdf/2403.10993)
- Spivak deconvolution plus median filter, with example data: https://github.com/EranStarkLab/CCH-deconvolution — [PMC9156687](https://pmc.ncbi.nlm.nih.gov/articles/PMC9156687/)
- CellExplorer `ce_MonoSynConvClick.m` (MATLAB, with English-2017-derived TP/FP lookup in `ce_ProbSynMat.mat`) — [GitHub](https://github.com/petersenpeter/CellExplorer/blob/master/calc_CellMetrics/ce_MonoSynConvClick.m)
- OmniConn / ConnCNN: https://github.com/XiaoqianSun0104/OmniCNN_Infer_Connectivity — [Sun et al. 2026](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1014615)
- Dyad: "Code will be made available upon reasonable request" — [Fink et al. 2025](https://www.biorxiv.org/content/10.1101/2025.01.16.633450.full)
- eANN code: not stated in the visible text — [Donner 2024](https://www.biorxiv.org/content/10.1101/2024.02.01.578336v1.full)

### Inferences
- Of the pretrained models, CoNNECT expects 1 ms ±50 ms raw counts, so it could serve as a zero-shot baseline or feature on your 1 ms CCGs. No pretrained model exists for sub-ms CCGs.

### Gaps
- Licenses for these repos were not checked.
- The CoNNECT GitHub path is given differently by different sources: github.com/shigerushinomoto/CoNNECT in the review vs. github.com/shigerushinomoto in the paper.

## Q5. Known limits: why nobody reports ~99%

### Takeaway
Four reasons. (1) Ground truth is scarce and biased toward strong connections. (2) Common input and functional similarity create real CCG peaks with no synapse. (3) Base rates are very low, so precision collapses unless FPR is about 10⁻⁵. (4) Methods are validated on their own simulations and fail out of distribution. Near-perfect precision is reported only at roughly 50–60% recall (Dyad). Your target is agreement with **expert labels** rather than synaptic truth, so it is better posed and could plausibly exceed published numbers. It is still bounded by labeler consistency, which no paper reports.

### Cited Findings
- False positives arise from functional similarity or common inputs. Shift predictors, GLMCC, and GLMs mitigate them, but "these methods are not perfect". The authors also note "inference will never be perfect" — [Kobayashi & Shinomoto 2024 review](https://arxiv.org/pdf/2403.10993)
- "the effective method may also depend on the simulation data"; developers prefer data that favor their method. The authors call for a third-party competition on experimental ground truth — [review](https://arxiv.org/pdf/2403.10993)
- Causality cannot be claimed without experimental manipulation. Synapse inference rests on converging circumstantial evidence and explanatory models — [Stevenson 2023, NBDT](https://arxiv.org/abs/2304.09699)
- English 2017: about 80% TPR at about 2–5% FPR, with weak connections likely missed — [English 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5659748)
- Dyad: perfect precision only up to about 47% recall on the in vivo ground truth, and precision above 0.99 only to recall 0.55–0.63 in simulation — [Fink 2025](https://www.biorxiv.org/content/10.1101/2025.01.16.633450.full)
- Detailed human-microcircuit simulations show correlated firing produces spurious peaks, and excluding peaks near zero lag costs sensitivity — [bioRxiv 2024.06.13.598937 / PMC12834110](https://pmc.ncbi.nlm.nih.gov/articles/PMC12834110/)
- CNNs collapse to about chance under a mean firing-rate shift, and no model generalized across E/I perturbations — [Sun 2026](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1014615)
- The best in vitro ground-truth MCC is 0.62 — [Sun 2026](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1014615); [Donner 2024](https://www.biorxiv.org/content/10.1101/2024.02.01.578336v1.full)

### Inferences
- What you can achieve is capped by label noise. Measure intra- and inter-rater agreement on a re-labeled subset and report classifier performance relative to that ceiling. "99%" is realistic only on clearly separated classes (e.g., best vs. clear negatives), or with an abstain/"ambiguous" band, mirroring Dyad's two-stage design (a low threshold, then manual curation).
- Given 1000:1 imbalance, report per-class precision/recall and PR-AUC on held-out sessions or animals, not pooled accuracy. Split by session to avoid pair leakage, since the same neuron appears in many pairs.

### Gaps
- No published measurement of expert agreement on CCG labels was found.
- No published accuracy figure is available on "expert-agreement subsets".
