# Mechanistic Interpretability of TabPFN via Sparse Autoencoders
## Research Proposal & Experimental Design

---

## Overview

This document outlines a research program applying sparse autoencoders (SAEs) to the internal representations of TabPFN, with the goal of (1) generating interpretable hypotheses about what drives predictions, and (2) using those hypotheses to identify and suppress spurious features — improving out-of-distribution generalization.

The inspiration is HypotheSAEs (Movva et al., ICML 2025), which applies SAEs to text embeddings to generate natural language hypotheses about what predicts a target variable. This work extends that paradigm to tabular in-context learners, where the interpretation step becomes more tractable (programmatic rather than LLM-dependent), and adds a downstream intervention: masking spurious SAE neurons to improve robustness.

The core pipeline is:

```
TabPFN representations → SAE → neuron selection → hypothesis generation
    → relevant/spurious classification → neuron masking → robust prediction
```

---

## Background

### TabPFN

TabPFN is a transformer trained via prior-data fitted networks (PFNs) to perform in-context classification on small tabular datasets. Given a support set and a query row, it produces a prediction without gradient-based fine-tuning. Its internal representations — per-row embeddings at intermediate transformer layers — encode rich statistical structure about the dataset, but this structure is opaque.

### Sparse Autoencoders for Interpretability

SAEs decompose dense, potentially polysemantic representations into sparse, monosemantic directions. Each hidden neuron in the SAE corresponds to an interpretable direction in the original representation space. Applied to LLM activations, SAE neurons have been shown to correspond to named concepts (Bricken et al., 2023; Templeton et al., 2024). The key hypothesis here is that the same principle applies to TabPFN representations: neurons encode tabular concepts such as "feature $j$ is far above its column mean" or "features $j$ and $k$ are jointly anomalous."

### HypotheSAEs

HypotheSAEs (Movva et al., 2025) formalizes a three-step pipeline: train an SAE on text embeddings, select predictive neurons via Lasso, and generate natural language interpretations of each neuron using an LLM. Each interpretation is a hypothesis about what predicts the target variable. This work directly extends that paradigm to the tabular setting, replacing LLM-based interpretation with programmatic characterization, and adding a downstream intervention step.

---

## Architecture & Setup

### Where to Extract Representations

TabPFN processes a dataset as a sequence of rows through a transformer. Candidate extraction points:

- **Final layer (pre-classification)**: Most task-relevant; least universal across datasets
- **Penultimate layer**: Best trade-off; recommended starting point
- **Full residual stream**: Most faithful to mechanistic interpretability tradition; highest compute cost

Start with the penultimate layer and treat layer choice as an ablation.

### Building the Representation Corpus

Since TabPFN datasets are small by design, a large corpus of (dataset, representation) pairs is cheap to construct:

1. Sample $N$ tabular datasets from OpenML or UCI (aim for $N \geq 500$, diverse in domain and feature count)
2. For each dataset, run TabPFN forward passes and extract per-row representations at the target layer
3. Concatenate all row representations into a single matrix for SAE training

This gives a representation corpus spanning many datasets, which is important for training a universal SAE rather than a dataset-specific one.

### SAE Architecture

Standard $k$-sparse autoencoder:

$$\hat{e} = W_\text{dec} \cdot \text{TopK}(W_\text{enc} \cdot e + b_\text{enc}) + b_\text{dec}$$

with reconstruction loss $\|e - \hat{e}\|_2^2$ and optional auxiliary sparsity penalty. Hidden dimension should be $4\text{–}16\times$ the representation dimension. Treat expansion factor and $k$ as hyperparameters.

---

## Neuron Interpretation: Two Approaches

This is the central methodological contribution of the tabular setting. Unlike text, tabular neuron interpretation can be done **programmatically** without an LLM, but LLM-based naming is available as an enhancement for complex interactions.

### Approach 1: Programmatic Interpretation (No LLM)

For each SAE neuron $n$:

1. **Identify activating rows**: collect the top-$K$ rows (across all datasets in the corpus) by activation strength on neuron $n$
2. **Compute per-feature z-scores**: for each activating row and each feature $j$, compute $z_{ij} = (x_{ij} - \mu_j) / \sigma_j$ using within-dataset statistics
3. **Rank features by mean $|z|$** across the top-$K$ rows — the highest-ranked features are the ones the neuron is most sensitive to
4. **Determine directionality**: is $z_j$ consistently positive (feature high), consistently negative (feature low), or mixed? Test with a sign-consistency score
5. **Test for interactions**: check whether the top two features co-activate more than expected under independence

This produces structured hypothesis strings automatically, for example:

- `"feature_3 is 2.1σ above mean"` (univariate, directional)
- `"feature_1 is low AND feature_7 is high"` (bivariate interaction)
- `"feature_5 deviates strongly from mean (direction mixed)"` (magnitude-only, e.g., outlier detector)

**Advantages**: no API cost, fully reproducible, fast, directly testable. Well-suited for hypotheses with clean univariate or low-order structure.

**Limitations**: misses higher-order interactions; hypothesis string quality degrades for polysemantic neurons. A neuron that fires on a complex combination of features will produce a misleading univariate label.

### Approach 2: LLM-Based Interpretation

For each SAE neuron $n$:

1. Retrieve the top-$K$ activating rows and their feature values, column names, and z-scores
2. Also retrieve $K$ random non-activating rows as contrast
3. Prompt an LLM (GPT-4o or Claude) with both sets, asking it to characterize what distinguishes the activating rows

Example prompt template:

```
You are analyzing rows from a tabular dataset. The following rows strongly activate
a learned feature detector. Your task is to identify what they have in common.

Activating rows (feature values and z-scores relative to column mean):
[rows with z-scores]

Non-activating rows:
[rows with z-scores]

Column names: [names if available, otherwise "feature_0", "feature_1", ...]

Describe in one sentence what pattern is shared by the activating rows.
Focus on relationships between feature values, not dataset-specific artifacts.
```

This produces richer hypotheses for interaction neurons, e.g.:

- `"rows where age is high relative to income, suggesting financial stress"`
- `"rows with multiple features simultaneously far from their means, indicating multivariate outliers"`

**Advantages**: handles complex interactions; can use semantic column names when available; produces human-readable output naturally.

**Limitations**: API cost at scale; prompt-sensitive; may hallucinate patterns; requires column names to be meaningful for the best results. On anonymized datasets (feature_0, feature_1, ...) the LLM adds limited value over the programmatic approach.

### Recommended Strategy

Use programmatic interpretation by default. Flag neurons where the top feature's mean $|z|$ is below a threshold (indicating the neuron may be capturing a diffuse or interaction pattern), and route those to the LLM interpreter. This hybrid approach minimizes cost while handling the hard cases.

---

## Neuron Selection: Which Neurons Are Predictive?

Following HypotheSAEs, use **Lasso regression** from neuron activations to the binary target label. The Lasso selects a sparse subset of neurons whose activations jointly predict the target. Pearson correlation per neuron is a faster but less principled alternative.

For each dataset independently:

1. Compute SAE activations for all rows
2. Run Lasso (or correlation) from activations to $y$
3. Retain neurons with nonzero Lasso coefficients (or $|r| > \tau$)
4. These are the **candidate predictive neurons** for this dataset

This is the step that makes the output dataset-specific even though the SAE is universal. The same neuron (e.g., "feature far above mean") may be predictive in one dataset and irrelevant in another.

---

## Classifying Hypotheses: Relevant vs. Spurious

This is the novel contribution beyond HypotheSAEs. The goal is to distinguish neurons that encode *genuine* predictive signal from those encoding *spurious* correlations that will fail under distribution shift.

### Criterion 1: Univariate Redundancy

A neuron is spurious if it encodes feature $j$, but feature $j$ is highly correlated with another feature $k$ that has a stronger Lasso coefficient. The hypothesis about $j$ is likely a proxy for $k$.

Detection: after Lasso selection, compute pairwise correlations among the features that top-activating neurons encode. Flag neurons whose primary feature correlates $> \tau_\text{corr}$ with a higher-ranked neuron's primary feature.

### Criterion 2: Cross-Dataset Inconsistency

A neuron that fires on a pattern unique to the training dataset — rather than a universal tabular phenomenon — is likely to be spurious. 

Detection: for each selected neuron, compute its activation entropy across the full corpus. Low-entropy neurons (only activate in a few datasets) are suspect. This requires the SAE to be trained universally (as recommended above).

### Criterion 3: Controlled Spurious Correlation Benchmark

The cleanest evaluation uses synthetic data where ground truth is known. Construction:

1. Generate a dataset with true features $X_\text{true}$ and label $y = f(X_\text{true}) + \epsilon$
2. Inject a spurious feature $X_\text{spur}$ correlated with $y$ in the training distribution but independent in the test distribution (e.g., $X_\text{spur} = y + \delta_\text{train}$ in train, $X_\text{spur} \sim \mathcal{N}(0,1)$ in test)
3. Run the full pipeline: does the SAE neuron encoding $X_\text{spur}$ get selected? Does it get classified as spurious?

This gives a precision/recall evaluation of the spuriousness classifier before touching real data.

### Criterion 4: Intervention-Based Validation (Ground Truth)

The ultimate test: mask a neuron (zero its activations at inference time) and measure the change in OOD accuracy. A neuron is spurious if masking it *improves* OOD accuracy and *maintains or reduces* in-distribution accuracy. This is expensive but provides causal evidence.

---

## Masking & Robust Prediction

Given a set of neurons classified as spurious, the intervention is:

$$\tilde{h} = h \odot m$$

where $h$ is the SAE activation vector and $m$ is a binary mask with $m_i = 0$ for spurious neurons. The masked activation is decoded back to representation space and passed to the TabPFN classification head (or used directly if working at the representation level).

Evaluate on:

- **In-distribution accuracy**: should be minimally degraded
- **OOD accuracy** (distribution-shifted test set): should improve
- **Spurious feature correlation**: should decrease

The trade-off between ID and OOD performance as a function of the masking threshold is the main result curve.

---

## Experiments

### Experiment A: Sanity Check — Do Neurons Track Row Statistics?

Compute ground-truth row statistics (Mahalanobis distance, per-feature z-scores, class proximity) and test whether SAE neurons correlate with these. Establishes that TabPFN representations encode interpretable tabular geometry.

### Experiment B: Hypothesis Generation on Real Datasets

Run the full pipeline on a diverse set of OpenML datasets with known feature importance (e.g., datasets with published feature importance analyses). Compare programmatic vs. LLM-generated hypotheses. Evaluate whether top selected neurons match known important features.

### Experiment C: Controlled Spurious Correlation

As described above — synthetic benchmark with injected spurious features. Full precision/recall evaluation of the spuriousness classifier and masking intervention. The primary quantitative result of the paper.

### Experiment D: Cross-Dataset Neuron Universality

Train SAE on representations from many datasets. Identify neurons that activate consistently across datasets from different domains. Ask: do these universal neurons correspond to domain-agnostic tabular concepts (outlier-ness, class boundary proximity, etc.)? This supports the "foundation model interpretability" framing.

### Experiment E: OOD Generalization on Real Shifted Data

Use datasets with known distribution shifts (e.g., WILDS tabular benchmarks, or train/test splits across hospitals, years, or geographies). Evaluate whether masking spurious neurons improves OOD accuracy on real shifts.

---

## Positioning & Related Work

| Work | Setting | Interpretation | Intervention |
|---|---|---|---|
| HypotheSAEs (Movva et al., 2025) | Text embeddings | LLM-based | None (hypothesis generation only) |
| Mechanistic interp (Elhage et al.) | LLM activations | Manual / LLM | Activation patching |
| IRM / DRO | Any | None | Training objective |
| **This work** | Tabular ICL (TabPFN) | Programmatic + LLM | Neuron masking at inference |

The key distinction from HypotheSAEs is the downstream intervention. The key distinction from causal/robust ML methods (IRM, DRO) is that the spurious feature identification is post-hoc and interpretable — you can read off *what* was masked and *why*.

---

## Next Steps

1. Set up representation extraction from TabPFN (penultimate layer, batch over OpenML datasets)
2. Train a basic SAE; verify reconstruction quality
3. Implement programmatic interpretation and run Experiment A
4. Design the synthetic spurious correlation benchmark (Experiment C)
5. Implement LLM interpreter and compare outputs to programmatic on Experiment B
