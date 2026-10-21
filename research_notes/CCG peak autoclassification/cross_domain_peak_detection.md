# Cross-domain automatic peak detection / peak-quality classification

## Chromatography / LC-MS peak picking and peak-quality classification

### Takeaway
LC-MS peak-quality classifiers come closest to the CCG task: short 1D intensity traces judged good, bad or ambiguous by one expert. Against expert labels they typically reach about 89–95% accuracy. The one 0.99 figure (PeakBot) is peak-vs-background on the authors' own data. The simplest strong baseline is two hand-crafted features (fit to a template shape, plus SNR from the fit residuals) fed to logistic regression. With a high-confidence threshold, this gets the FDR among kept peaks down to 0–5%, at the cost of discarding many good peaks.

### Cited Findings
- **PeakOnly** (Melnikov, Tsentalovich, Yanshole, *Anal. Chem.* 2020, 92(1):588–592). Two CNNs run in sequence. The first sorts each ROI into noise, peak or uncertain peak; the second finds peak boundaries for integration. The authors say it approaches "the highest possible precision" for true peaks. — [pure.nsu.ru record](https://pure.nsu.ru/portal/en/publications/deep-learning-for-the-precise-peak-detection-in-highresolution-lcms-data(db3c476d-cf68-4b4b-a888-89332fd729cb)/export.html); [code mirror](https://science.ecosyste.ms/projects/114543)
- PeakOnly's reported accuracy is about 89%, as cited by Kumler et al. 2023. I could not get the primary paper to confirm this. — [Kumler et al. 2023, PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10612323/)
- NeatMS authors describe PeakOnly as more precise than conventional pickers but less sensitive. They also note PeakOnly could not be retrained. — [NeatMS preprint, bioRxiv 2020](https://www.biorxiv.org/content/10.1101/2020.08.09.242727v1)
- **NeatMS** (Gloaguen, Kirwan, Beule; preprint 2020, *Anal. Chem.* 2022):
  - Architecture: a small CNN with 2 conv layers, a max-pool between them, then 2 dense layers and a 3-class softmax (high quality / acceptable / noise).
  - Input: a 2×120 matrix per peak, made of a scaled intensity vector plus a binary peak-window mask.
  - Training: about 5,000 labeled peaks for the pre-trained model and about 2,500 for transfer learning, split 80/10/10. The labels came from one expert ("trainer").
  - Results: ROC curves are shown but no AUC or accuracy number is given in the text; the authors say it "closely resembles the expert knowledge of the trainer."
  - The high-quality class recovered about 79% of chemical standards, and high plus acceptable together recovered over 90%. — [bioRxiv 2020](https://www.biorxiv.org/content/10.1101/2020.08.09.242727v1)
- **EVA** (Guo et al., *Anal. Chem.* 2021) is a CNN that classifies peak images. Its reported accuracy is 90–95%, as cited by Kumler et al. 2023; I could not reach the primary paper. — [Kumler et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10612323/)
- **Kumler, Hazelton, Ingalls, "Picky with peakpicking"** (*BMC Bioinformatics* 2023):
  - Data: four HILIC datasets labeled by a single MS expert as Good, Bad, Ambiguous or Stans-only. Ambiguous (about 5%) and Stans-only features were dropped before fitting. No formal inter-rater statistic is given; informal checks found "minimal overlap between Good and Bad."
  - Raw feature mix: only about 12–16% were Good; about 69–73% were Bad.
  - Metric 1, peak shape: the maximum Pearson r between the raw trace and a small set of beta-distribution templates (α = 2.5–5, β = 5).
  - Metric 2, SNR: computed from the residuals after fitting the best template.
  - Model: two-feature logistic regression. At a 0.5 threshold, accuracy was 92.1% and 94.4% on two datasets; overall FDR was 19.6% while keeping 77.1% of good features.
  - At a 0.9 threshold: FDR fell to 0–4.6% across the four datasets, but only 26–39% of good features were kept.
  - Headline: false positives fell from 70–80% to 1–5%.
  - A prior 19-feature model (Kantz et al.) reached 80% good-feature recovery at 34% FDR on a second cohort. — [PMC10612323](https://pmc.ncbi.nlm.nih.gov/articles/PMC10612323/)
- **PeakBot** (Bueschl et al., *Bioinformatics* 2022):
  - Method: detects local maxima, then a custom CNN classifies a standardized RT×m/z patch around each one as peak apex or background.
  - Accuracy: 0.99 at peak-vs-background on the training and independent validation sets used for development.
  - Training: as few as about 100 reference features. — [PMC9237678](https://pmc.ncbi.nlm.nih.gov/articles/PMC9237678); [bioRxiv](https://www.biorxiv.org/content/10.1101/2021.10.11.463887.full.pdf)
- **Kensert et al.** (*J. Chromatogr. A* 2022):
  - Model: a CNN that takes a whole RPLC chromatogram and outputs peak locations, probabilities and areas.
  - Training: about 1,000,000 simulated chromatograms only, no real labels.
  - Results: ROC-AUC 0.996 on simulated validation. On real data it matched or beat a Savitzky-Golay derivative method, with 8.6% more true positives.
  - The authors warn that simulated data may not capture real chromatogram variability. — [VUB research portal](https://researchportal.vub.be/en/publications/convolutional-neural-network-for-automated-peak-detection-in-reve/); [arXiv 2010.13841](https://export.arxiv.org/abs/2010.13841)
- **Risum & Bro, GC-MS**: a CNN peak classifier reached AUC 0.95 and beat the competing models. — [KU research portal](https://test01.ku.dk/:obvius/pureproxy/3974268/en/publications/using-deep-learning-to-evaluate-peaks-in-chromatographic-data)
- **Brunel 2023 study**: a CNN classifying XCMS ROIs into 3 types with manual labeling criteria. It reported 85.5% overall accuracy, 98.8% sensitivity and 97.8% selectivity. — [Brunel repository](https://bura.brunel.ac.uk/handle/2438/26405?mode=full); [RSC suppl.](https://www.rsc.org/suppdata/d3/va/d3va00005b/d3va00005b1.pdf)
- **XCMS centWave and MZmine 2** both produce a problematic number of false-positive peaks and also miss real ones (*Anal. Chem.* 2017). — [PubMed 28752757](https://pubmed.ncbi.nlm.nih.gov/28752757/)
- An ML filter on nontargeted LC-MS data removed up to 90% of false peaks without losing true positives (*Anal. Chem.* 2019), per a secondary summary. — [JCI reference list](https://www.jci.org/references/scholar/41725/B77)

### Inferences
- The Kumler recipe transfers almost directly to CCGs:
  - Shape feature: correlation of the bins around 1–3 ms lag with a sharp-peak template.
  - SNR feature: peak height over the residual SD after fitting the baseline.
  - Model: logistic regression with an adjustable threshold.
  - CCG Poisson counts would use a Poisson deviance or z-score in place of the Gaussian residual SD.
- Even the best of these papers agree with experts at only about 92–95%. The 99% figures appear only when (a) the ambiguous class is dropped, (b) a high-confidence threshold is used and the uncertain middle is rejected, or (c) the task is easy peak-vs-background with heavy class separation. A ≥99% target for CCGs is therefore realistic only with an "uncertain → human review" band.
- NeatMS's 2×120 input (trace plus window mask) is a good template for a CCG CNN: the normalized CCG plus a mask over the 1–3 ms window. Its 2.5–5k-label training budget is a plausible scale.
- Kensert shows that a CNN trained on simulated data alone can work. This fits CCGs well, because synthetic Poisson CCGs with an injected short-latency peak are easy to generate. The usual sim-to-real caveat applies.

### Gaps
- I could not get primary-text accuracy numbers for PeakOnly (89%) or EVA (90–95%); both come second-hand from Kumler et al.
- I found no published inter-annotator agreement for LC-MS peak labels. Every study used one expert.
- I did not retrieve MS-DIAL peak-quality accuracy against expert labels.

## NMR, Raman/XRD, and gamma-ray spectroscopy peak detection

### Takeaway
NMR deep pickers are trained on large synthetic libraries and validated qualitatively against experts. I found no clean, peer-reviewed accuracy-versus-expert figure for NMR, Raman, XRD or gamma-ray peak detection.

### Cited Findings
- **DEEP Picker** (Li, Hansen, Yuan, Brüschweiler-Li, Brüschweiler, *Nat. Commun.* 2021):
  - Model: a CNN with 8 hidden conv layers, trained on many synthetic 2D NMR spectra of known composition with varying crowdedness.
  - Results: it identifies overlapping peaks that are hard for expert spectroscopists. It was tested on proteins and a metabolomics mixture. — [PMC8410766](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8410766/)
- **DEEP Picker1D**: trained on a library of 5,000 synthetic 1D NMR spectra. It is paired with Voigt Fitter for fully automated 1D analysis (*Magn. Reson.* 2023). — [PMC10539790](https://pmc.ncbi.nlm.nih.gov/articles/PMC10539790); [MR 4:19 2023](https://mr.copernicus.org/articles/4/19/2023/mr-4-19-2023.pdf)
- **Gamma-ray spectroscopy**:
  - HPGe-Compton Net (arXiv 2025) is a small 1D CNN with 2 conv layers, max-pool, dropout and a 128-unit dense layer. It regresses peak counts rather than detecting peaks, and gave a 5× reduction in measurement time at comparable precision. — [arXiv 2508.01106](https://arxiv.org/pdf/2508.01106)
  - A 1D CNN on simulated NaI spectra reached 0.94 accuracy at identifying 32 isotopes (conference abstract). — [iThemba indico](https://indico.tlabs.ac.za/event/138/contributions/3721/)

### Inferences
- The NMR lesson is synthetic-data training with known ground truth. For CCGs this means simulating Poisson counts on a slow baseline, with or without an injected monosynaptic peak.
- The gamma-ray models show a 2-conv-layer 1D CNN is enough for spectra of a few hundred to a few thousand bins. A CCG of 21–601 bins is smaller still.

### Gaps
- I did not search Raman or XRD peak detection in depth, so I have no figures for them.
- I found no NMR or gamma-ray paper reporting accuracy against expert labels; their benchmarks use synthetic ground truth or downstream quantities.

## ECG QRS, EEG spike and calcium-imaging event detection

### Takeaway
QRS detection is the clearest case where classical filter-plus-adaptive-threshold methods reach about 99%+. Pan-Tompkins (1985) detected 99.3% of beats, and learned hybrids report over 99.9% precision. But the task is easier than CCG peaks (high SNR, stereotyped shape, a tolerance window), and the numbers depend heavily on implementation and tolerance. EEG spike detection with deep nets reaches expert level by AUC (0.98), not 99% accuracy.

### Cited Findings
- **Pan & Tompkins** (*IEEE TBME* 1985, BME-32(3):230–236) correctly detected 99.3% of QRS complexes on the 24-hour MIT/BIH arrhythmia database. The method uses a bandpass filter, slope, amplitude and width features, and adaptive thresholds. — [Cornell PDF](https://people.ece.cornell.edu/land/courses/ece5030/labs/s2014/Pan_Tompkins.pdf); [Wikipedia](https://en.wikipedia.org/wiki/Pan%E2%80%93Tompkins_algorithm)
- Re-implementations of Pan-Tompkins vary widely on the same MIT-BIH data:
  - A Holter study found 90.95% recall and 99.56% precision; its NN + gradient-boosted-tree hybrid reached 98.11% recall and 99.91% precision. — [arXiv 2011.09303](https://arxiv.org/pdf/2011.09303)
  - A thesis implementation reported 99.93% sensitivity and 100% positive predictivity. — [SciTePress 2013](https://www.scitepress.org/Papers/2013/41952/pdf/index.html)
- Matching tolerances used in the QRS literature range from 60 to 160 ms, which makes reported sensitivities hard to compare. — [CinC 2021](https://www.cinc.org/2021/Program/accepted/267.html)
- A compact DNN on the MIT-BIH noise-stress set reached about 95.6% sensitivity and 91.0% precision, so performance falls sharply in noise. — [Frontiers in Physiology 2024](https://www.frontiersin.org/articles/10.3389/fphys.2024.1384356/full)
- **SpikeNet** (Jing et al., *JAMA Neurol.* 2019/2020):
  - Training: a DNN on 9,571 scalp EEGs, evaluated with 10-fold cross-validation.
  - Results: AUC 0.980 for single discharges vs 0.882 for the industry-standard detector. It was better calibrated than experts (0.041 vs 0.183 mean calibration error), and the authors say it performs at or above fellowship-trained experts.
  - A later study on a different split found lower AUCs (0.855–0.914). — [PMC6806668](https://pmc.ncbi.nlm.nih.gov/articles/PMC6806668); [ProtoEEGNet arXiv](https://arxiv.org/pdf/2312.10056)
- **Calcium imaging**:
  - CASCADE (Rupprecht et al., *Nat. Neurosci.* 2021) uses ground truth from electrophysiology, not human labels: more than 35 h from 298 neurons. It resamples ground truth to match each new dataset's noise level. — [bioRxiv](https://www.biorxiv.org/content/10.1101/2020.08.31.272450v2)
  - Dotti et al. (*Cell Calcium* 2024) built ground truth from a consensus of 3 experts. Their deep model's output did not differ significantly from annotations by 6 experts. — [BORIS PDF](https://boris.unibe.ch/196575/3/dotti_cell_calcium_2024.pdf)

### Inferences
- CASCADE's trick of resampling the training data to match the target noise level carries over to CCGs. CCG noise is set by spike counts, so training examples could be thinned or resampled to the same count regime as each pair.
- The QRS case shows that 99%+ comes from high SNR plus stereotyped shape. Sparse CCGs from low-rate pairs are nearer the noise-stress regime (about 91–96%).
- Both SpikeNet and Dotti treat "matches inter-expert variability" as the realistic bar. Measuring agreement between two human CCG labelers would set the achievable ceiling.

### Gaps
- I did not verify a specific "99.8% sensitivity" deep-net QRS figure; none of the sources I found gives exactly that number.

## Gravitational-wave, astronomy transient and particle-physics classifiers

### Takeaway
When the signal shape is known, matched filtering is the optimal baseline, and CNNs reproduce its sensitivity at lower compute rather than beating it. For CCGs this argues for a template or likelihood-ratio feature (a sharp peak at 1–3 ms against the baseline) as the core signal, with learned models layered on top.

### Cited Findings
- **George & Huerta, "Deep Filtering"** (2017/2018, real LIGO data): sensitivity comparable to matched filtering at much lower compute, and more resilient to glitches. Matched filtering had an edge in their own plot because it used the test-set noise PSD. — [arXiv 1711.07966](https://arxiv.org/pdf/1711.07966); [arXiv 1711.03121](https://arxiv.org/abs/1711.03121)
- **Gabbard, Williams, Hayes, Messenger** (*PRL* 2018): a CNN reproduces the sensitivity of a matched-filter search for binary black hole signals. — [ar5iv 1712.06041](https://ar5iv.arxiv.org/html/1712.06041)
- **ZTF braai** (Duev et al., *MNRAS* 2019): a CNN real/bogus classifier for transient detections, labeled with the Zwickyverse tool. It reports "low false negative and false positive rates" and was deployed on Edge TPUs; the abstract gives no numbers. — [arXiv 1907.11259](https://arxiv.org/abs/1907.11259)

### Inferences
- A CCG peak at known lag (1–3 ms) and known width is a textbook matched-filter case. A template-correlation or Poisson likelihood-ratio statistic should carry most of the signal before any learning.

### Gaps
- I did not search particle-physics bump hunting (sideband fits, BumpHunter, weakly supervised CWoLa) or retrieve its numbers.
- I could not retrieve braai's exact FPR/FNR or training set size from the full text.

## Common recipes and ease of shipping

### Takeaway
Three recipes recur across fields:
1. A matched filter or template fit to get shape and SNR features, then a threshold or logistic regression/GBM (Pan-Tompkins, Kumler).
2. A small 1D/2D CNN with 2–8 conv layers on about 100–5,000 expert labels, or on large synthetic sets (NeatMS, PeakBot, DEEP Picker, Kensert).
3. Images of traces fed to a CNN (EVA).

Agreement with experts is about 89–95% at a single threshold. Near-perfect precision (FDR ≤1–5%) comes only by rejecting an uncertain band.

### Cited Findings
- Two features plus logistic regression reached 92–94% accuracy, and 0–5% FDR at threshold 0.9. — [Kumler 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10612323/)
- NeatMS is a small CNN with 2 conv and 2 dense layers, trained on about 2.5–5k labels; the transfer-learned model needs about 2,500. — [NeatMS bioRxiv](https://www.biorxiv.org/content/10.1101/2020.08.09.242727v1)
- PeakBot needs about 100 reference features and reports 0.99 peak-vs-background accuracy. — [PMC9237678](https://pmc.ncbi.nlm.nih.gov/articles/PMC9237678)
- EVA classifies peak images with a CNN at 90–95%, and PeakOnly reaches 89% (both second-hand). — [Kumler 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10612323/)
- A neural network plus gradient-boosted trees hybrid for QRS reached 99.91% precision. — [arXiv 2011.09303](https://arxiv.org/pdf/2011.09303)
- Kensert's simulation-trained CNN reached AUC 0.996 on simulated data. — [arXiv 2010.13841](https://export.arxiv.org/abs/2010.13841)

### Inferences
Options ranked by ease of shipping for CCGs (CPU, sklearn/pytorch):
1. Template-correlation plus Poisson-SNR features into sklearn logistic regression or a gradient-boosted model, with a 3-way output (accept / reject / review). This is the cheapest, interpretable option and works with a few hundred labels.
2. A NeatMS-style tiny 1D CNN in pytorch (2 conv layers) on the normalized CCG plus a lag-window mask, pre-trained on synthetic Poisson CCGs and fine-tuned on about 1–3k human labels. It trains in minutes on CPU at this input size.
3. An ensemble of 1 and 2, or features plus CNN embeddings into a gradient-boosted model.

Rendering CCGs as images (the EVA approach) adds cost with no clear gain for single-channel 1D traces.

### Gaps
- No source compared hand-crafted features + GBM against a CNN on the same expert labels within one field.
- No source reports ≥99% overall agreement with experts for peak-quality calls on noisy short traces when ambiguous cases are kept.
