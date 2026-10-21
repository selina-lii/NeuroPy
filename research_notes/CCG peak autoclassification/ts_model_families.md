# Time-series classification model families as candidates for CCG peak-quality classification

## Q1. ROCKET / MiniRocket / MultiRocket / HYDRA: accuracy, speed, sample efficiency, aeon/sktime availability

### Takeaway
The ROCKET family is within about 0.7 accuracy points of the HIVE-COTE 2 ceiling on the 112-dataset UCR benchmark, and trains roughly 200x faster in total. MultiRocket-Hydra (MR-Hydra) is the strongest member. HC2 still wins when there are fewer than about 300 training cases; MR-Hydra ranks first at 300+ cases, which is our regime. All of these ship as scikit-learn-style classes in `aeon`.

### Cited Findings
- Bake-off redux (Middlehurst, Schäfer, Bagnall 2023/24) evaluates newer algorithms against the previous best in each category on 112 UCR problems plus 30 new datasets. It concludes that "MultiROCKET+Hydra" and "HIVE-COTEv2" perform significantly better than other approaches. — [arXiv 2304.13029](https://arxiv.org/abs/2304.13029)
- Mean accuracy over 112 UCR datasets × 30 resamples (higher is better):

  | Classifier | Mean accuracy |
  |---|---|
  | HC2 | 0.891 |
  | MR-Hydra | 0.884 |
  | MultiROCKET | 0.881 |
  | MiniROCKET | 0.874 |
  | Hydra | 0.870 |
  | ROCKET | 0.868 |
  | RDST | 0.876 |
  | QUANT | 0.867 |
  | DrCIF | 0.864 |
  | WEASEL 2.0 | 0.874 |
  | FreshPRINCE | 0.855 |
  | 1NN-DTW | 0.756 |

  — [Bake-off redux HTML](https://arxiv.org/html/2304.13029)
- Train time over 142 problems (Table 19 of the paper):

  | Classifier | Total | Median | Max |
  |---|---|---|---|
  | HC2 | 263.89 h | 15.28 min | 65.66 h |
  | MR-Hydra | 1.33 h | 0.13 min | 0.13 h |

  The authors say MR-Hydra is about as accurate as HC2 but orders of magnitude faster. — [Bake-off redux HTML](https://arxiv.org/html/2304.13029)
- Effect of training-set size (Table 16, average rank, lower is better):
  - 1–99 training cases: HC2 ranks first (2.70), MR-Hydra second (3.68).
  - 100–299 cases: HC2 ranks first (2.81).
  - 300–699 cases: MR-Hydra ranks first (3.17).
  - 700+ cases: MR-Hydra ranks first (2.67).

  — [Bake-off redux HTML](https://arxiv.org/html/2304.13029)
- Within the convolution family, the paper describes the accuracy gaps as small: MR-Hydra is nearly 2% better than ROCKET on average. ROCKET with a ridge classifier is conceptually a single-layer CNN with random kernels. — [Bake-off redux HTML](https://arxiv.org/html/2304.13029)
- MiniRocket keeps "essentially the same accuracy" as ROCKET, is "up to 75 times faster on larger datasets", and trains and tests on all 109 UCR datasets in under 10 minutes. — [MiniRocket, arXiv 2012.08791](https://arxiv.org/abs/2012.08791)
- HYDRA is "simple, fast, and accurate", faster and more accurate than the best dictionary methods, and "can be combined with ROCKET and its variants to further improve the accuracy". — [Hydra, arXiv 2203.13652](https://arxiv.org/abs/2203.13652)
- aeon provides these classes:
  - Convolution-based: `MiniRocketClassifier`, `MultiRocketClassifier`, `MultiRocketHydraClassifier`, `HydraClassifier`, `RocketClassifier`, `Arsenal`.
  - Hybrid: `HIVECOTEV2`.
  - Interval and shapelet: `QUANTClassifier`, `RDSTClassifier`.

  — [aeon classification API](https://www.aeon-toolkit.org/en/stable/api_reference/classification.html)
- aeon supports Python 3.9–3.12. Some `all_extras` dependencies may fail to install on macOS ARM. — [aeon installation](https://www.aeon-toolkit.org/en/stable/installation.html)

### Inferences
- We have thousands to tens of thousands of labels, the regime where MR-Hydra ranks first. HC2's advantage is confined to fewer than 300 cases, and its runtime is impractical for frequent retraining.
- A CCG has about 100–600 bins. MiniRocket or MR-Hydra on about 10^4 series should train in seconds to minutes on CPU, and the model pickles as a small sklearn-style object. These are inferred from the timings above, not measured on CCGs.
- The ridge or logistic head over random-kernel features can be reweighted by class (`class_weight`) for our roughly 20 imbalanced labels. Accuracy-centric benchmark results may not reflect macro-F1 on imbalanced classes.
- Interpretability is limited: features are pooled kernel responses (PPV, max). Kernel-level attribution is possible but not standard.

### Gaps
- I did not verify sktime's current coverage of the ROCKET family; aeon is the maintained successor used by the bake-off authors.
- I found no published accuracy for the ROCKET family under heavy class imbalance with about 20 classes.
- I did not extract per-dataset Hydra timings.

## Q2. Deep supervised classifiers (InceptionTime, ResNet-1D, FCN, TimesNet, PatchTST); HC2 as the ceiling

### Takeaway
InceptionTime ties MiniROCKET on UCR (0.874), and H-InceptionTime is slightly ahead (0.876). ResNet (0.833) trails, and forecasting-oriented architectures such as TimesNet do poorly as classifiers. HC2 (0.891) is the accuracy ceiling.

### Cited Findings
- On the 112 UCR datasets:
  - InceptionTime: 0.874, matching MiniROCKET.
  - H-InceptionTime: 0.876 in Table 12, but 0.874 in Table 14 (the paper is inconsistent).
  - ResNet: 0.833.
  - CNN: 0.727.

  The authors suggest H-InceptionTime could match HC2 and MR-Hydra if it avoided occasional very poor results. — [Bake-off redux HTML](https://arxiv.org/html/2304.13029)
- H-InceptionTime was excluded from the timing comparison because it ran on GPUs. — [Bake-off redux HTML](https://arxiv.org/html/2304.13029)
- On 91 UCR datasets, TimesNet averages 57.2% and VisionTS 73.4%, against 83.5% for TiViT and 82.6% for Mantis. — [TiViT, arXiv 2506.08641](https://arxiv.org/html/2506.08641)
- aeon's deep classifiers include `InceptionTimeClassifier`, `ResNetClassifier`, `FCNClassifier`, `LITETimeClassifier`, `TimeCNNClassifier` and `EncoderClassifier`. — [aeon classification API](https://www.aeon-toolkit.org/en/stable/api_reference/classification.html)
- aeon's `dl` extra depends on TensorFlow ≥2.14 and Keras ≥3.6, not PyTorch. — [aeon pyproject.toml](https://raw.githubusercontent.com/aeon-toolkit/aeon/main/pyproject.toml)
- CoNNECT, the closest real application, is a small 1D CNN trained on CCGs. Its design:
  - Input: 100 bins of 1 ms over ±50 ms, with the ±2 ms centre removed.
  - Layers: one conv layer (kernel 10, 5 channels, tanh), average pooling, a 100-unit hidden layer, and two outputs (connection probability and PSP size). About 50k parameters in total.
  - Training: about 80,000 simulated CCG pairs from a 1,000-neuron MAT network, 20 epochs.
  - Comparison: it beat plain cross-correlation, jittering and an extended GLM in MCC, and was roughly comparable to GLMCC. CoNNECT was better on MAT data and GLMCC on Hodgkin–Huxley data.
  - Real data: it found 0.42–0.61% connectivity in monkey PF, IT and V1 recordings.

  — [Endo et al. 2021, Sci Rep / PMC8187444](https://pmc.ncbi.nlm.nih.gov/articles/PMC8187444/)
- CoNNECT's authors note that no ground truth exists for the real data; validation was split-half consistency only. 5 conv channels were chosen because 1 underfit and 10 overfit. — [PMC8187444](https://pmc.ncbi.nlm.nih.gov/articles/PMC8187444/)

### Inferences
- A tiny CNN in the style of CoNNECT is a proven baseline for CCG classification. With 10^4 labels, InceptionTime-scale models (about 400k parameters) are feasible on CPU, but they buy little accuracy over MiniRocket on benchmarks.
- aeon's deep models pull in TensorFlow. A PyTorch stack (raw torch, or a library such as tsai) may suit a desktop app better if torch is already used for foundation-model features.
- PatchTST and TimesNet are forecasting-first. TimesNet's classification numbers on UCR are poor, so neither is a priority.

### Gaps
- I found no PatchTST classification numbers on UCR in the sources fetched.
- I did not verify the tsai package's model list or version.
- I found no FCN average in the bake-off text.
- CoNNECT's exact MCC values appear only in its figures.

## Q3. Time-series foundation models as frozen feature extractors

### Takeaway
Frozen-embedding foundation models reach about 78–80% average accuracy on UCR-128 with an SVM or random-forest head, below the ROCKET family's roughly 0.87–0.88 on UCR-112. The two numbers are not directly comparable because the dataset sets differ. Classification-specific models (Mantis, 8M parameters, Apache-2.0) are best; forecasting models (Chronos-2, TimesFM) embed poorly for classification.

### Cited Findings
- UCR-128 averages for frozen features (TIC-FM paper, Table 1):

  | Method | Average accuracy | Average rank |
  |---|---|---|
  | Mantis + SVM | 79.06% | 3.91 |
  | Mantis + RF | 78.67% | — |
  | MOMENT-125M + SVM | 77.98% | 3.95 |
  | MOMENT + RF | 77.51% | — |
  | Mantis + MLP | 63.53% | — |
  | MOMENT + MLP | 44.51% | — |
  | TIC-FM (in-context, no training) | 80.01% | 3.59 |

  The authors say results are "driven as much by the optimization behavior of the classifier as by the quality of the learned representations." — [Fang et al., arXiv 2602.00620](https://arxiv.org/pdf/2602.00620)
- With only 10% of the labels, Mantis+SVM reaches 71.2% and MOMENT+SVM 70.1%. At 60% of the labels they reach 80.8% and 79.9%. — [arXiv 2602.00620](https://arxiv.org/pdf/2602.00620)
- Mantis:
  - Architecture: ViT-style, about 8M parameters (8.11M on Hugging Face).
  - Pre-training: contrastive, on about 7M series. The ICML 2026 version describes pre-training on synthetic data only.
  - Input: fixed length 512, reached by interpolation.
  - Results: beats NuTime by 1.77% and MOMENT by 1.53% with frozen features, and has the lowest calibration error.

  — [Mantis arXiv 2502.15637](https://arxiv.org/html/2502.15637v1); [PMLR v306](https://proceedings.mlr.press/v306/feofanov26a.html); [HF Mantis-8M](https://huggingface.co/paris-noah/Mantis-8M)
- Mantis packaging and usage:
  - Install: `pip install mantis-tsfm`, Apache-2.0.
  - Checkpoints: Mantis-8M, MantisPlus, UTICA, MantisV2.
  - Frozen features: sklearn-style `MantisTrainer(...).transform(X)`, with a recommended intermediate layer (`return_transf_layer=2`).
  - Multichannel: `MultichannelProjector` (PCA) or a learnable `LinearChannelCombiner` adapter.
  - Fine-tuning on UCR-128 reaches 85.69 ± 0.06% with a BatchNorm + linear head.
  - The README says CPU fine-tuning is "even feasible."

  — [Mantis GitHub](https://github.com/vfeofanov/mantis)
- MOMENT: the frozen-embedding protocol uses an RBF SVM, 512-length input and patch size 8, evaluated on 91 UCR datasets. MOMENT-1-large has 0.3B parameters, is MIT-licensed, and comes in small, base and large sizes. — [MOMENT arXiv 2402.03885](https://arxiv.org/pdf/2402.03885); [HF MOMENT-1-large](https://huggingface.co/AutonLab/MOMENT-1-large)
- Linear probe on 24 UCR/UEA datasets (accuracy / F1):

  | Model | Accuracy | F1 |
  |---|---|---|
  | Moirai-2 | 0.714 | 0.692 |
  | TimesFM | 0.611 | 0.563 |
  | Chronos-2 | 0.376 | 0.230 |

  — [Chronicle, arXiv 2605.20268](https://arxiv.org/html/2605.20268)
- A study on electronic-nose data found frozen Chronos-2 and MOMENT embeddings did not generalize consistently; fine-tuned Chronos-2 did better. — [arXiv 2606.27672](https://arxiv.org/pdf/2606.27672)
- Chronos-Bolt sizes are tiny 9M, mini 21M, small 48M and base 205M, Apache-2.0, with CPU inference supported. The model card is forecasting-only and does not mention embeddings or classification. — [HF chronos-bolt-base](https://huggingface.co/amazon/chronos-bolt-base)
- Moirai-1.1-R-base has 91.4M parameters and is licensed **CC-BY-NC-4.0** (non-commercial). It is tagged as a forecasting model. — [HF moirai-1.1-R-base](https://huggingface.co/Salesforce/moirai-1.1-R-base)

### Inferences
- Among foundation models, Mantis is the best fit: it is classification-native, small enough for CPU, Apache-2.0, has an sklearn-like API, and resizes to 512 (a CCG can be interpolated).
- On UCR, frozen foundation-model features do not beat MiniRocket. They are probably most useful concatenated with MiniRocket features, or fine-tuned, rather than used alone.
- Forecasting models (Chronos, TimesFM) are weak classification embedders. Moirai's non-commercial licence matters only if the app is ever distributed commercially.
- Classifier choice matters: SVM, RF or a normalized logistic head beat an MLP on frozen features.

### Gaps
- I found no paper in this search that compares frozen foundation-model features with MiniRocket or MR-Hydra on the same datasets. The roughly 79% vs 87% comparison mixes UCR-128 with UCR-112, so treat it as indicative only.
- I did not verify TimesFM's or UniTS's licence or classification numbers.
- I found no CPU inference timings for Mantis or MOMENT; Mantis experiments used a V100 GPU.

## Q4. Image-based approaches (line plots, GAF, pretrained vision backbones, VLMs)

### Takeaway
Frozen pretrained vision transformers on a 2D rendering of the series (TiViT) slightly beat time-series foundation models on UCR (81.6% vs 80.1% for Mantis), and the two are complementary (83.1% combined). VLMs reading plots beat VLMs reading numbers as text, but trail dedicated classifiers. There is no evidence that these methods replicate human visual judgement.

### Cited Findings
- TiViT's method:
  - Rendering: the series is split into patches of length √T, the patches are stacked as a grayscale image, and a frozen ViT reads the image.
  - Features: mean-pooled tokens from an intermediate layer, fed to logistic regression.
  - Backbones: OpenCLIP ViT-H/14 (layer 14 of 33), SigLIP 2 and DINOv3. DINOv2, MAE and ConvNeXt-XXL were also tested.

  — [TiViT, arXiv 2506.08641](https://arxiv.org/html/2506.08641)
- TiViT results:
  - UCR-128 linear probing: TiViT 81.6%, Mantis 80.1%, MOMENT 79.0%, TiViT+Mantis 83.1%, TiViT+MOMENT 82.7%.
  - UEA-27: TiViT 72.0%, Mantis 72.4%, TiViT+Mantis 73.7%.
  - TiViT beats Mantis on UCR (p = 0.003) but not on UEA.
  - ConvNeXt-XXL scores 82.1 and MAE backbones 72.7–76.7.
  - Intermediate layers (about 40–70% of depth) are best; the final layer is far from best.
  - Code: github.com/ExplainableML/TiViT.

  — [TiViT](https://arxiv.org/html/2506.08641)
- ViTST (NeurIPS 2023) renders irregularly sampled multivariate series as line-graph RGB images and fine-tunes a pretrained ViT. The authors say why natural-image pretraining transfers "remains unexplored." — [arXiv 2303.12799](https://arxiv.org/abs/2303.12799)
- "Plots unlock time-series understanding" (Google, 2024) tested GPT-4o, GPT-4o-mini and Gemini 1.5 Pro/Flash:
  - Plots beat text in 38 of 42 results.
  - GPT-4o's functional-form identification improved 122.7% with plots.
  - 10-shot fall detection, sensitivity/specificity: GPT-4o 0.92/0.81 and Gemini Pro 0.84/0.95 with plots, against a dedicated SVM's 0.96/0.96.
  - The paper frames the approach as analogous to how humans benefit from visualisation, but does not claim the models perceive like humans.

  — [arXiv 2410.02637v2](https://arxiv.org/html/2410.02637v2); [Google Research blog](https://research.google/blog/unlocking-the-power-of-time-series-data-with-multimodal-models/)
- MLLM4TS renders each channel as a colour-coded line plot in one composite image for a VLM, with patch-to-time alignment. — [arXiv 2510.07513](https://arxiv.org/html/2510.07513)
- Gramian angular fields (Wang & Oates, IJCAI 2015) gave results competitive with 2015-era methods on 20 datasets. I found no clean head-to-head against modern 1D models. — [IJCAI 2015](https://www.ijcai.org/Abstract/15/553)

### Inferences
- Rendering a CCG exactly as reviewers see it (bars, a null band, the same axes) and taking features from intermediate layers of a frozen CLIP, DINOv2 or ConvNeXt is a cheap experiment. It is the only family that directly encodes "what the human saw."
- TiViT's best backbone is ViT-H (about 600M+ parameters, an estimate), which is heavy for CPU inference over 10^5 pairs. ConvNeXt or ViT-B variants are the practical tier.
- VLM classification is costly per call, needs network access, and is less accurate than dedicated models. It suits explanation or spot-checking better than bulk labelling.

### Gaps
- I found no study testing whether image-based models agree with human visual labels better than 1D models do.
- I found no GAF-vs-raw comparison on modern benchmarks.
- I have no exact CPU throughput for ViT feature extraction.

## Q5. Multi-input designs (two resolutions, null/baseline trace, ACGs as channels)

### Takeaway
No benchmark addresses this directly. The design patterns available are multivariate channels for ROCKET-family models and Mantis adapters; per-channel embedding plus concatenation (TiViT); and CoNNECT's single 1 ms CCG with the ±2 ms centre removed. Different-length inputs (1 ms vs 0.033 ms bins) must be resampled to a common length or handled as separate feature blocks.

### Cited Findings
- Mantis handles multichannel input either with a PCA `MultichannelProjector` or with a learnable `LinearChannelCombiner` trained jointly with the head. The paper says these adapters reduce memory and model channel interdependence. — [Mantis GitHub](https://github.com/vfeofanov/mantis); [Mantis arXiv](https://arxiv.org/html/2502.15637v1)
- TiViT processes each channel separately and concatenates the embeddings. — [TiViT](https://arxiv.org/html/2506.08641)
- Mantis requires inputs whose length is a multiple of 32 and recommends interpolating to 512. — [Mantis GitHub](https://github.com/vfeofanov/mantis)
- CoNNECT uses a single 1 ms CCG with the ±2 ms centre removed and no other channels. It augmented by rescaling CCG counts; its Methods say ×2 and ×4, its Results ×1/4 and ×1/2. — [PMC8187444](https://pmc.ncbi.nlm.nih.gov/articles/PMC8187444/)

### Inferences
- Simplest design: treat the CCG, the null/jitter mean, and possibly (CCG − null)/σ as channels on a shared lag axis, and pass them to `MultiRocketHydraClassifier` or a 1D CNN. The high-resolution trace becomes either a second feature block (separate MiniRocket transform, concatenated) or is resampled.
- ACGs of the reference and target neurons are naturally extra channels of the same length.
- Rescaling augmentation (from CoNNECT) suits count-valued CCGs whose firing rates vary.

### Gaps
- I found no published ablation on multi-resolution or null-channel inputs for CCG classification.

## Q6. Self-supervised / contrastive pre-training on unlabeled CCGs (TS2Vec, TF-C, etc.)

### Takeaway
TS2Vec-style self-supervised encoders reach about 0.83 average accuracy on UCR. That is below MiniRocket's 0.874 on UCR-112, and similar to frozen foundation models. Pre-training on hundreds of thousands of in-domain unlabeled CCGs is plausible, but there is no published evidence it beats supervised MiniRocket at our label count.

### Cited Findings
- TS2Vec (AAAI 2022) reports average accuracy gains of 2.4% on 125 UCR datasets and 3.0% on 29 UEA datasets over the previous best unsupervised representation methods. — [arXiv 2106.10466](https://arxiv.org/abs/2106.10466v2)
- A third-party UCR table lists TS2Vec at 0.832 and TS-TCC at 0.757. The dataset count is unclear in the extract. — [arXiv 2311.11335](https://arxiv.org/pdf/2311.11335)
- Mantis itself is a contrastive pre-trained encoder. Its ICML version pre-trains on synthetic data only. The TIC-FM variant trained only on synthetic data reaches 79.75% on UCR. — [PMLR v306](https://proceedings.mlr.press/v306/feofanov26a.html); [arXiv 2602.00620](https://arxiv.org/pdf/2602.00620)
- At 10–60% label fractions on UCR, frozen pre-trained encoders with SVM or RF heads range from 70% to 81%. — [arXiv 2602.00620](https://arxiv.org/pdf/2602.00620)

### Inferences
- The more promising route is to fine-tune or continue contrastive pre-training of Mantis (8M parameters, CPU-feasible) on our unlabeled CCGs, rather than training TS2Vec from scratch.
- Self-supervised pre-training pays off mainly when labels are scarce. With 10^4 labels, supervised MiniRocket or MR-Hydra is the baseline to beat.

### Gaps
- I found no verified TF-C UCR averages.
- I found no study of self-supervised pre-training on CCGs or spike-train data specifically.
- I found no direct TS2Vec-vs-MiniRocket comparison at matched label counts.
