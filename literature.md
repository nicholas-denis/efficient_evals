# Literature

Some background reading for efficient evaluation, broken down into 3 main stages. Each with paper links, repos (when available), a short summary, etc.

1. **Initial subsetting:** choose a small item set up front, before seeing the new model's answers.
2. **Prediction-powered inference (PPI):** combine cheap predictions on every item with a few real evaluations, with valid CIs.
3. **Active inference:** choose the next items adaptively, from the answers seen so far.


## 1. Initial subsetting

- **[Anchor Points: Benchmarking Models with Much Fewer Examples](https://arxiv.org/abs/2309.08638)** · Vivek, Ethayarajh, Yang, Kiela, *EACL 2024* · Code: [rvivek3/AnchorPoints](https://github.com/rvivek3/AnchorPoints) (no licence)
  - Models' confidence on pairs of items is strongly correlated across models, so 1–30 representative "anchor" items rank models better than uniform sampling.
  - Needs past models' item-level results; gives rankings and point estimates, no CIs.

- **[tinyBenchmarks: Evaluating LLMs with Fewer Examples](https://arxiv.org/abs/2402.14992)** · Maia Polo et al., *ICML 2024* · Code: [felipemaiapolo/tinyBenchmarks](https://github.com/felipemaiapolo/tinyBenchmarks) (MIT); experiments: [felipemaiapolo/efficbench](https://github.com/felipemaiapolo/efficbench); data: [huggingface.co/tinyBenchmarks](https://huggingface.co/tinyBenchmarks)
  - Selects about 100 items per benchmark (e.g. 100 of MMLU's 14K) with IRT and anchor points, and estimates full scores with IRT-based estimators (IRT, p-IRT, gp-IRT). Releases tiny versions of the Open LLM Leaderboard, MMLU, HELM and AlpacaEval 2.0.
  - The standard "fixed small subset + model-based estimate" baseline. Accuracy depends on the IRT model fitting the new model; no design-based CI.

- **[Random Is Almost Enough? Stable and Low-Cost Benchmark Compression via BestRand](https://arxiv.org/abs/2611.00883)** · Ling et al., *arXiv 2026* · Code: [George-Ling3/BestRand](https://github.com/George-Ling3/BestRand) (MIT)
  - Random subsets are usually accurate but have a long tail of large errors. BestRand keeps the best of 128 random subsets: the one whose mean scores for 5 probe models best match a larger random pool.
  - Cheap, and needs only a handful of probe models. In survey terms it is balanced sampling on the probes' scores; the subset mean comes without a CI.

- **[Efficient Benchmarking of Language Models](https://arxiv.org/abs/2308.11696)** · Perlitz et al., *NAACL 2024*
  - Studies the cost–reliability trade-off on HELM with a new reliability measure (DIoR): a correct ranking often needs only a fraction of the examples, cutting compute by 100× or more.
  - Practical guidance on benchmark design choices; aimed at rankings rather than per-model scores.

- **[Efficient Lifelong Model Evaluation in an Era of Rapid Progress](https://arxiv.org/abs/2402.19472)** · Prabhu et al., *NeurIPS 2024*
  - Sort & Search ranks test items by difficulty using previously evaluated models, then evaluates a new model on a few items to place it. About 1000× less compute across 31,000 models on ~2M-item benchmarks.
  - Assumes one difficulty ordering fits every model (the authors' stated bottleneck); approximate accuracy, no CI.

- **[metabench — A Sparse Benchmark of Reasoning and Knowledge in Large Language Models](https://arxiv.org/abs/2407.12844)** · Kipnis et al., *ICLR 2025* · Code: [adkipnis/metabench](https://github.com/adkipnis/metabench)
  - Uses results from over 5,000 models to keep under 3% of six Open LLM Leaderboard benchmarks (28,632 items). IRT abilities then reconstruct each benchmark's score with 1.24% RMSE on average.
  - Shows how far IRT compression can go with very rich history; still model-based, with no CI.

- **[How Benchmark Prediction from Fewer Data Misses the Mark](https://arxiv.org/abs/2506.07673)** · Zhang, Dorner, Hardt, *NeurIPS 2025* · Code: [socialfoundations/benchmark-prediction](https://github.com/socialfoundations/benchmark-prediction) (MIT)
  - Compares 11 methods on 19 benchmarks. A random sample plus a regression fitted on it beats most methods, and every method degrades when the new model is better than all past models.
  - The key cautionary paper: subset methods rely on model similarity, and its own AIPW-style estimator beats the plain random-sample mean only modestly.

- **[Efficient Benchmarking Is Just Feature Selection and Multiple Regression](https://arxiv.org/abs/2605.25773)** · Bowyer, Locatelli, Cao, *arXiv 2026* · Code: [sambowyer/mrmr_eval](https://github.com/sambowyer/mrmr_eval) (MIT)
  - Treats benchmark prediction as regression with feature selection: mRMR picks the items and kernel ridge regression predicts the full score. Lower error and higher rank correlation than existing methods, for binary and continuous metrics.
  - A fast, stable and simple baseline for item choice; still a prediction, with no design-based CI.

- **[MMTEB: Massive Multilingual Text Embedding Benchmark](https://arxiv.org/abs/2502.13595)** · Enevoldsen et al., *ICLR 2025* · Code: [embeddings-benchmark/mteb](https://github.com/embeddings-benchmark/mteb) (Apache-2.0) · `embeddings` `retrieval`
  - Over 500 embedding tasks in 250+ languages. Cuts cost by choosing tasks through inter-task correlation (preserving model rankings) and by shrinking retrieval sets through hard-negative sampling.
  - The reference for subsetting embedding evaluations. In retrieval, embedding the corpus is usually the main cost, so skipping queries saves less than skipping LLM prompts does.

- **[Evaluation Examples are not Equally Informative: How should that change NLP Leaderboards?](https://aclanthology.org/2021.acl-long.346/)** · Rodriguez et al., *ACL 2021* · Code: [facebookresearch/irt-leaderboard](https://github.com/facebookresearch/irt-leaderboard) (Apache-2.0, archived)
  - Fits a Bayesian item response theory (IRT) model to a leaderboard (item difficulty and discrimination, model ability), and uses it to find informative items and annotation errors.
  - The case for choosing items by how informative they are, rather than uniformly; the IRT basis for several entries below.

**Tools**
- [nd-ball/py-irt](https://github.com/nd-ball/py-irt) (MIT): Bayesian IRT in Python (1PL, 2PL, 4PL); Fluid Benchmarking uses it to fit its 2PL models.

## 2. Prediction-powered inference

Run the expensive evaluation on a few items, predict it everywhere else, and use the few real results to correct the predictions' bias. In survey terms, this is the difference or regression (GREG) estimator.

**Core methods**

- **[Prediction-Powered Inference](https://arxiv.org/abs/2301.09633)** · Angelopoulos, Bates, Fannjiang, Jordan, Zrnic, *Science 2023* · Code: [aangelopoulos/ppi_py](https://github.com/aangelopoulos/ppi_py) (MIT)
  - Combines a small labelled set with predictions on a large unlabelled set (mean prediction + mean residual on the labelled items), with valid CIs for means, quantiles and regression coefficients.
  - The base estimator of the PPI family. Validity holds for any predictor; only efficiency depends on its quality.

- **[PPI++: Efficient Prediction-Powered Inference](https://arxiv.org/abs/2311.01453)** · Angelopoulos, Duchi, Zrnic, *arXiv 2023* · Code: [aangelopoulos/ppi_py](https://github.com/aangelopoulos/ppi_py) (MIT)
  - Adds a tuned weight on the predictions, so the CI adapts to prediction quality and is never wider than using the labels alone. Also cheaper to compute.
  - The practical default. Mozer (below) shows it corresponds to the survey GREG estimator.

- **[Cross-Prediction-Powered Inference](https://arxiv.org/abs/2309.16598)** · Zrnic, Candès, *arXiv 2023*
  - When no pre-trained predictor exists, trains one on the labelled data with cross-fitting and then debiases. More powerful and more stable than splitting off part of the labels for training.
  - The template for predictors fitted on a run's own labels, e.g. from item features when there is no history.

- **[Stratified Prediction-Powered Inference for Hybrid Language Model Evaluation](https://arxiv.org/abs/2406.04291)** · Fisch et al., *arXiv 2024*
  - Stratifies the data and allocates labels across strata, giving valid and much tighter CIs when the automatic rater's accuracy varies between strata.
  - A natural fit for benchmarks with subjects or categories.

- **[PPI is the Difference Estimator: Recognizing the Survey Sampling Roots of Prediction-Powered Inference](https://arxiv.org/abs/2603.19160)** · Mozer, *arXiv 2026*
  - Shows the PPI mean estimator is the survey difference estimator (Cassel et al., 1976), and PPI++ corresponds to GREG (Särndal et al.).
  - Points to what survey sampling adds: calibration, optimal allocation and design-based diagnostics.

**Predicting from other models' results (matrix completion)**

- **[CollabEval: Statistically Efficient Collaborative Model Evaluation via Matrix Completion](https://arxiv.org/abs/2607.05046)** · Fisch et al. (Google), *arXiv 2026* · no public code found
  - Treats evaluation as completing a models × prompts score matrix. A low-rank reconstruction from historical runs is used as the control variate in a PPI-type estimator, giving unbiased estimates and valid CIs.
  - The matrix-completion + PPI design closest to our plan; its algorithms are fully specified in the appendix.

**Retrieval and RAG**

- **[ARES: An Automated Evaluation Framework for Retrieval-Augmented Generation Systems](https://arxiv.org/abs/2311.09476)** · Saad-Falcon, Khattab, Potts, Zaharia, *NAACL 2024* · Code: [stanford-futuredata/ARES](https://github.com/stanford-futuredata/ARES) (Apache-2.0) · `RAG`
  - Fine-tunes small LM judges on synthetic data to score context relevance, answer faithfulness and answer relevance. PPI with a few hundred human labels gives the CIs.
  - A worked PPI pipeline for RAG evaluation.

- **[Reliable Confidence Intervals for Information Retrieval Evaluation Using Generative A.I](https://arxiv.org/abs/2407.02464)** · Oosterhuis et al., *KDD 2024* · `retrieval` `embeddings`
  - Combines LLM relevance labels with a small set of reliable labels to place CIs around IR metrics. Two methods: one based on PPI, and one based on conformal risk control that handles ranking metrics per query and document.
  - Directly relevant to embedding and retrieval evaluation, where metrics such as nDCG aren't plain per-item accuracies.





**Libraries**
- [EmertonData/glide](https://github.com/EmertonData/glide) (Apache-2.0): PPI++, stratified PPI, predict-then-debias and active statistical inference, with uniform, stratified, active and cost-optimal samplers, for means. Paper: [Martinon, Merad, Raki, arXiv 2026](https://arxiv.org/abs/2605.31278).
- [cimo-labs/cje](https://github.com/cimo-labs/cje) (MIT): calibrates LLM-judge scores against a sample of ground-truth labels, with valid uncertainty and paired comparisons. Listed among Inspect AI's extensions.
- [aangelopoulos/ppi_py](https://github.com/aangelopoulos/ppi_py) (MIT): reference implementation of PPI and PPI++ (means, quantiles, regressions).


## 3. Active inference

Choose items one at a time or in rounds, using what has been observed so far, while keeping estimates unbiased with valid CIs. There are two families:
- active sampling with known selection probabilities, which is design-based;
- computerised adaptive testing (CAT), which relies on an IRT model.

**Active sampling with valid inference**

- **[Efficient Evaluation of LLM Performance with Statistical Guarantees](https://arxiv.org/abs/2601.20251)** · Wu, Nair, Candès, *arXiv 2026* · Code: [skbwu/efficiently-evaluating-llms](https://github.com/skbwu/efficiently-evaluating-llms) (Apache-2.0)
  - FAQ treats benchmarking as finite-population inference. A Bayesian factor model fitted on past models predicts the new model, questions are chosen adaptively, and Pro-Active Inference keeps the CIs valid. Up to 5× effective sample size.
  - The closest existing system to our goals. Its "uniform" baseline is a Bernoulli design, which overstates gains compared with a plain random-sample mean.

- **[Pro-Active Inference](https://arxiv.org/abs/2610.34681)** · Wu, Nair, Maechler, Candès, *arXiv 2026* · Code: [skbwu/pro-active-inference](https://github.com/skbwu/pro-active-inference) (Apache-2.0)
  - The without-replacement version: picks the next item from the remaining pool, updates the predictor online, and is finite-sample unbiased with asymptotically valid CIs. Beats sequential active inference in most settings across 8 datasets.
  - Also shows when extra adaptivity hurts compared with plain PPI or uniform sampling, with diagnostics for why.

- **[Active Evaluation Acquisition for Efficient LLM Benchmarking](https://arxiv.org/abs/2410.05952)** · Li, Ma, Ballesteros, Benajiba, Horwood, *ICML 2025*
  - Learns a subset-selection policy, including a reinforcement-learning one, that exploits dependencies between test examples to predict the outcomes it didn't acquire.
  - Prediction-based, with no design-based CI. Its learned policy could still be used inside a probability design.

- **[Prediction-Powered Active Testing](https://arxiv.org/abs/2607.08347)** · Ashouritaklimi, Kilian, Huang, Rainforth, Caron, *arXiv 2026*
  - Adds a prediction-powered control variate to active testing's LURE estimator and derives acquisition rules for it. Valid CIs with fewer labels.
  - Uses a fixed proxy as the control variate, whereas Pro-Active Inference updates its predictor.

- **[Active Statistical Inference](https://arxiv.org/abs/2403.03208)** · Zrnic, Candès, *ICML 2024* · Code: [tijana-zrnic/active-inference](https://github.com/tijana-zrnic/active-inference) (no licence)
  - Labels items with probability tied to the predictor's uncertainty and relies on predictions where it is confident. Valid CIs and tests, with far fewer labels than non-adaptive designs.
  - The core "sampling with known probabilities + PPI" design.

- **[Robust Sampling for Active Statistical Inference](https://arxiv.org/abs/2511.08991)** · Li, Zrnic, Candès, *NeurIPS 2025*
  - Interpolates optimally between uniform and active sampling according to the quality of the uncertainty scores, so the estimator is never worse than with uniform sampling.
  - A principled guard against poor uncertainty estimates.

- **[Optimized Labeling Resource Allocation for Prediction-Assisted Inference via OPAL](https://arxiv.org/abs/2606.03211)** · Ma, Candès, *arXiv 2026*
  - Learns the labelling policy, within a class of smooth policies, that minimises the estimator's variance, turning raw uncertainty scores into a data-adaptive design.
  - Another fix for brittle uncertainty scores in active inference.

- **[Can Unconfident LLM Annotations Be Used for Confident Conclusions?](https://arxiv.org/abs/2408.15204)** · Gligorić, Zrnic, Lee, Candès, Jurafsky, *NAACL 2025* · Code: [kristinagligoric/confidence-driven-inference](https://github.com/kristinagligoric/confidence-driven-inference) (MIT)
  - Confidence-Driven Inference uses LLM annotations and their confidence to choose which items get human labels. Valid CIs, never worse than human labels alone, and over 25% fewer human labels in three settings.
  - Active inference with an LLM judge as the predictor.

- **[Active Measurement: Efficient Estimation at Scale](https://arxiv.org/abs/2507.01372)** · Hamilton, Lai, Zhao, Maji, Sheldon, *NeurIPS 2025*
  - Importance-samples units for human labels, improves the model with each new batch, and refines an unbiased Monte Carlo estimate with CIs.
  - Close to Pro-Active Inference (the predictor is updated as labels arrive), but without the regression adjustment in the estimator.



**Adaptive testing (IRT-based)**

- **[Fluid Language Model Benchmarking](https://arxiv.org/abs/2509.11106)** · Hofmann et al., *COLM 2025* · Code: [allenai/fluid-benchmarking](https://github.com/allenai/fluid-benchmarking) (Apache-2.0)
  - Fits IRT on existing results and selects items adaptively for each model, as in computerised adaptive testing. Higher validity and lower variance on MMLU with 50× fewer items.
  - IRT abilities raise validity and adaptive selection lowers variance; the target is ability, not a design-based accuracy CI.

- **[Adaptive Testing for LLM Evaluation: A Psychometric Alternative to Static Benchmarks](https://arxiv.org/abs/2511.04689)** · Li et al., *ICML 2026* · Code: [Peiyu-Georgia-Li/ATLAS](https://github.com/Peiyu-Georgia-Li/ATLAS) (no licence; R)
  - ATLAS selects items by Fisher information from calibrated item banks, needing up to 90% fewer items; e.g. it matches whole-bank ability estimates with 41 items on HellaSwag.
  - Strong for ability and rankings. Accuracy reconstructed from ability is model-based, with no valid CI.

- **[Confident Rankings with Fewer Items: Adaptive LLM Evaluation with Continuous Scores](https://arxiv.org/abs/2601.13885)** · Balkır, Pernthaller, Basaldella, Hernández-Orallo, Collier, *EMNLP 2026* · Code: [trismik/continuous-cat](https://github.com/trismik/continuous-cat) (CC BY-NC 4.0) · `continuous scores` `embeddings`
  - Extends IRT-based adaptive testing to continuous bounded scores (ROUGE, BLEU, embedding-based metrics, LLM judges) with a heteroskedastic normal model and adaptive stopping. 99% accuracy on confident rankings using 2% of the items.
  - The CAT reference for metrics that aren't right/wrong.

**Stopping and anytime-valid intervals**

- **[Knowing When to Stop: Bayesian Optimal Stopping for LLM Evaluations](https://arxiv.org/abs/2608.14425)** · Pilditch, *arXiv 2026* · Code: [UKGovernmentBEIS/optstop](https://github.com/UKGovernmentBEIS/optstop) (MIT)
  - Hierarchical Bayesian stopping: keeps sampling where uncertainty is high and stops where estimates are precise or stable. Removed 57–97% of planned trials in a 200-item, 10-epoch study.
  - Already an Inspect AI extension (through its `EarlyStopping` hook). It decides when to stop, not which items to run.

- **[Estimating Means of Bounded Random Variables by Betting](https://arxiv.org/abs/2010.09686)** · Waudby-Smith, Ramdas, *JRSS-B 2024* · Code: [gostevehoward/confseq](https://github.com/gostevehoward/confseq)
  - Confidence intervals and time-uniform confidence sequences for bounded means, sampling with or without replacement.
  - Needed whenever a run stops on the data (e.g. "stop when the CI is narrow enough") and the CI must stay valid.
