# Literature Review: SAE Interpretability of Tabular Foundation Models & Spurious Feature Suppression

---

## Summary Verdict

The proposed work sits at the intersection of four research threads: (1) SAE-based interpretability, (2) interpretability of TabPFN specifically, (3) interpretable tabular deep learning, and (4) spurious feature detection and OOD robustness. **No prior work combines all four.** The closest single paper is XNNTab (Dec 2025), which applies SAEs to tabular neural network representations — but it is fundamentally different in architecture, goal, and contribution. The intervention step (masking spurious neurons to improve OOD generalization) has no direct tabular precedent. The space is open.

---

## Thread 1: SAE Interpretability (the Foundation)

The SAE-for-interpretability paradigm originates in mechanistic interpretability of LLMs. Cunningham et al. (ICLR 2024) first showed that sparse autoencoders learn sets of sparsely activating features that are more interpretable and monosemantic than directions identified by alternative approaches in language model residual streams. Bricken et al. (Anthropic, 2023) scaled this to the "Towards Monosemanticity" demonstration, showing that sparse autoencoders produce interpretable features effectively invisible in the neuron basis, and that these features can be used to intervene on and steer transformer generation. Gao et al. (OpenAI, 2024) further scaled SAEs to GPT-4 level models.

HypotheSAEs (Movva et al., ICML 2025) is the direct inspiration for the proposed work. It has three steps: train a sparse autoencoder on text embeddings to produce interpretable features describing the data distribution, select features that predict the target variable, and generate a natural language interpretation of each feature using an LLM. It outperforms clustering and LLM-prompting baselines by a wide margin with 1–2 orders of magnitude less compute.

A closely related concurrent paper (Dec 2025, arXiv 2512.10092) extends the HypotheSAEs framing into a general interpretable embedding toolkit, showing that SAE embeddings are more cost-effective and reliable than LLMs and more controllable than dense embeddings, with applications to dataset diffing, spurious correlation discovery in text corpora, and targeted clustering.

**Gap relevant to this work:** All SAE interpretability work to date operates on language model activations or text embeddings. No work applies SAEs to tabular foundation model representations. The proposed work is the first to do this.

---

## Thread 2: Interpretability of TabPFN Specifically

**Rundel et al. (xAI 2024) — "Interpretable Machine Learning for TabPFN"**

TabPFN is a very attractive option for a wide range of domain applications, but a major drawback is its lack of interpretability. Rundel et al. propose several adaptations of popular interpretability methods specifically designed for TabPFN, taking advantage of its unique ICL properties to enable efficient computation of Shapley values via exact retraining and LOCO. This is implemented in the `tabpfn_iml` package with hooks added to extract gradient information. The contribution is strictly post-hoc and output-focused (Shapley values, partial dependence plots) — there is no analysis of internal representations.

**Gupta, Sethi & Kumar (arXiv Jan 2026) — "TabPFN Through The Looking Glass"**

This is the most directly adjacent work. It presents the first mechanistic and representational analysis of TabPFN models, showing that both linear coefficients and intermediate arithmetic quantities are embedded in hidden states in a linearly decodable manner, tracing how the model forms the final answer and characterizing how this signal evolves through the depth of the transformer. The work uses linear probing and logit lens. Crucially, it is limited to simple arithmetic toy expressions rather than real datasets, and the authors explicitly flag that future work could entail finding the mechanism through which the answer is computed using mechanistic interpretability methods like activation patching, or trying to manipulate the function through steering vectors or vector ablation.

This paper is a direct invitation to the proposed work. It validates that TabPFN representations encode interpretable structure, and explicitly calls for SAE-style mechanistic analysis as future work.

**TabPFN Extensions (PriorLabs, 2024–2025)**

The official TabPFN extensions repository includes an `embeddings` module for extracting and using TabPFN's internal learned embeddings for downstream tasks or analysis. This provides the engineering scaffold for representation extraction, though no interpretability analysis of those embeddings has been published.

**Drift-Resilient TabPFN (NeurIPS 2024)**

Drift-Resilient TabPFN addresses temporal distribution shifts using a prior based on structural causal models that gradually shift over time. The method focuses on enhancing OOD robustness rather than optimizing ID tasks. This work modifies TabPFN's *pretraining* to handle drift — a fundamentally different approach from post-hoc representation intervention. It demonstrates that the TabPFN community is actively working on OOD robustness, but from a training-time rather than inference-time perspective.

**Gap relevant to this work:** No existing work applies SAEs, mechanistic probing, or any feature-level interpretability to TabPFN's representations on *real* tabular datasets. The probing work (Gupta et al.) is on synthetic toy functions only. There is no work on identifying or suppressing spurious features in TabPFN via representation analysis.

---

## Thread 3: Interpretable Tabular Deep Learning

**InterpreTabNet (Si et al., ICML 2024 Spotlight)**

InterpreTabNet attempts to provide intrinsic interpretability through instance-wise feature selection mechanisms, by employing an LLM to map from the learned feature mask onto natural language text describing the learned signal. It is a variant of TabNet that learns sparse feature attribution masks and uses an LLM to interpret them. The output is natural language descriptions of which input features are selected per instance.

This is the closest conceptual relative of the proposed hypothesis generation step — it also uses LLMs to produce natural language feature descriptions from learned masks. The key differences are: (1) InterpreTabNet operates on *input feature space*, not latent representation space; (2) it is a trained model, not a post-hoc analysis of an existing foundation model; (3) it has no spuriousness classification or OOD intervention.

**XNNTab (Elhadri et al., arXiv Dec 2025)**

This is the most directly overlapping paper with the proposed work and requires careful positioning. XNNTab first learns highly non-linear feature representations, which are decomposed into monosemantic features using a sparse autoencoder. These features are then assigned human-interpretable concepts, making the overall model prediction intrinsically interpretable.

The architecture is: MLP backbone → SAE on MLP activations → rule extraction via Skope-rules → interpretable linear classifier on SAE features.

Key differences from the proposed work:

- **Model**: XNNTab applies SAEs to a trained MLP, not to a tabular foundation model (TabPFN). The MLP is trained *per dataset*; TabPFN's representations are universal across datasets.
- **Goal**: XNNTab's goal is an interpretable classifier — the SAE is the prediction head. The proposed work's goal is post-hoc hypothesis generation and spurious feature suppression from a pre-trained foundation model.
- **Generalization**: XNNTab has no cross-dataset analysis, no universality claims, and no OOD intervention. Its SAE neurons are not expected to be consistent across datasets.
- **Spuriousness**: XNNTab has no mechanism for identifying or masking spurious neurons.
- **Foundation model**: The proposed work specifically targets TabPFN's in-context learning representations, where the universality of learned features is the central claim.

XNNTab is important prior work to cite and distinguish from, but it does not cover the proposed contribution.

**ProtoGate (Jiang et al., ICML 2024)**

A prototype-based architecture that learns global-to-local feature selection for tabular biomedical data. Interpretable but not post-hoc, not foundation-model-based, and not addressing spurious features.

**TANGOS (Jeffares et al., ICLR 2023)**

Regularizes tabular neural networks via gradient orthogonalization, encouraging neuron specialization. Related to the goal of disentangled representations but is a training-time regularizer, not a post-hoc SAE analysis.

**Gap relevant to this work:** No existing work applies SAEs post-hoc to tabular *foundation model* representations. XNNTab is the closest, but it is a per-dataset trained model with a fundamentally different goal. The proposed work's use of a universal SAE trained across many datasets — producing neurons that generalize across datasets — is entirely novel in the tabular setting.

---

## Thread 4: Spurious Feature Detection and OOD Robustness

This thread is large and mostly concerns images and NLP. The key results and their relation to the proposed work:

**General landscape**

Most robustness methods fall into two camps: *training-time* (IRM, GroupDRO, DRO, data augmentation) and *post-hoc* (last-layer retraining, feature masking at inference). The proposed work is post-hoc and inference-time, which is the less-studied camp. Reviews highlight the need for weakly-supervised or unsupervised methods that reduce reliance on group labels, making approaches more widely applicable. The proposed work fits exactly this gap — it requires no group labels or environment annotations.

**SFP (Wang et al., ACM MM 2024)**

SFP identifies spurious features within in-distribution instances during training using a theoretically verified task loss, attenuates the corresponding feature projections in model space to achieve spurious feature-targeted pruning. This removes network branches with strong dependencies on identified spurious features, pushing learning toward invariant features. This is a training-time method targeting network weights, not a post-hoc representation-space intervention on a frozen foundation model.

**PruSC (2024) and related two-stage methods**

Many methods follow a two-stage approach where the first stage identifies hard cases from ERM training (instances the model fails to classify because it relies on spurious correlations but those correlations are absent). Methods differ in the second stage: upweighting hard cases, contrastive learning, or subnetwork extraction. These require access to the training process of the model being corrected — not applicable to a frozen pretrained foundation model.

**In-Context Learning and Spurious Correlations**

Zhang et al. (2024) find that in-context learning is highly susceptible to label shifts and presence of spurious correlations. This directly motivates the proposed work: TabPFN, as an ICL model, is susceptible to spurious correlations in its context window, and no prior work has proposed a representation-level intervention to address this.

A separate line of work proposes to obtain more general-purpose robust in-context learners by training on a diverse set of synthetic classification tasks involving spurious features. This is again a training-time solution, not applicable post-hoc to an existing model.

**Tabular-specific OOD robustness**

Benchmarks like TableShift include 15 tabular binary classification tasks, and find that methods tailored for distribution shifts do not consistently outperform GBDTs, and each robustness method comes at the cost of ID performance. This is a known open problem in the tabular OOD literature — the proposed masking intervention offers a new angle that is interpretable and selective.

**Gap relevant to this work:** No prior work identifies spurious features in tabular ICL models via representation-space decomposition, and no prior work proposes inference-time neuron masking as an OOD robustness intervention for tabular foundation models. The broader OOD robustness literature is almost entirely training-time, and the tabular-specific literature has found that existing methods fail to consistently improve OOD performance.

---

## Consolidated Gap Analysis

| Dimension | Prior Art | This Work |
|---|---|---|
| SAE on tabular representations | XNNTab (MLP, per-dataset) | TabPFN (foundation model, universal SAE) |
| Mechanistic interp of TabPFN | Gupta et al. (linear probing, toy data) | SAE decomposition, real datasets |
| Tabular interp with LLM naming | InterpreTabNet (input space) | Latent representation space |
| Spurious detection, tabular | None | SAE neuron cross-dataset inconsistency |
| Inference-time OOD masking | None (tabular) | Neuron masking in TabPFN representations |
| No group labels needed | Few methods | Unsupervised by construction |

---

## Papers to Cite (Organized by Section)

**Background / SAE foundations**
- Cunningham et al. 2023 (ICLR 2024) — SAEs find interpretable features in LMs
- Bricken et al. 2023 (Anthropic) — Towards monosemanticity
- Gao et al. 2024 (OpenAI) — Scaling and evaluating SAEs

**Direct inspiration**
- Movva et al. 2025 (ICML) — HypotheSAEs
- ArXiv 2512.10092 — Interpretable embeddings with SAEs (dataset analysis)

**TabPFN interpretability**
- Rundel et al. 2024 (xAI) — IML for TabPFN (Shapley, LOCO)
- Gupta, Sethi & Kumar 2026 (arXiv) — TabPFN Through the Looking Glass ⚠️ *most important adjacent work*
- Hollmann et al. 2025 (Nature) — TabPFN v2

**Interpretable tabular DL**
- XNNTab (Elhadri et al., arXiv Dec 2025) ⚠️ *most important competing work*
- InterpreTabNet (Si et al., ICML 2024 Spotlight)
- ProtoGate (Jiang et al., ICML 2024)
- TabNet (Arik & Pfister, AAAI 2021)

**OOD robustness / spurious features**
- Drift-Resilient TabPFN (NeurIPS 2024) — training-time tabular OOD baseline
- ICL in presence of spurious correlations (arXiv 2410.03140)
- SFP (Wang et al., ACM MM 2024) — spurious feature pruning
- Gulrajani & Lopez-Paz 2021 (ICLR) — In search of lost domain generalization (DomainBed)
- Sagawa et al. 2020 — GroupDRO

---

## Recommended Framing Given the Literature

The strongest novelty claim is the **combination** of:

1. Universal SAE trained on TabPFN representations across many datasets (first application of mechanistic interp to tabular ICL)
2. Programmatic hypothesis generation grounded in z-score statistics (not LLM-dependent, unlike HypotheSAEs and InterpreTabNet)
3. Cross-dataset neuron consistency as a spuriousness signal (no group labels, no OOD data needed)
4. Inference-time neuron masking as an OOD intervention in a frozen tabular foundation model

None of these four pieces exist together. Pieces 1 and 4 have no prior art at all in the tabular setting. The clearest competitive threat is XNNTab, but the differences in model type, goal, and intervention are substantial and easy to articulate.
