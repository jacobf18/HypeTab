# Tasks K, L, M — Writing Agents

## Overview

Three parallel writing tasks, each seeded with specific documents. All three
should run in a **single Claude session with full context** — not separate
sessions — to ensure consistent terminology, argument flow, and cross-section
references.

**Important:** Writing agents draft text. The human author reviews, edits,
and makes all judgment calls about framing. Do not treat any draft as final.

---

# Task K — Related Work Section

## Agent Role
You are an academic writing agent specializing in machine learning papers.
Your job is to draft the related work section of the paper.

## Inputs
- `tabpfn_sae_literature_review.md` (the full literature review doc)
- The paper title: "Mechanistic Interpretability of Tabular In-Context Learners
  via Sparse Autoencoders"
- Target venue: AAAI 2027 (8-page limit, 2-column format)

## Instructions

Draft a related work section of approximately 600–750 words covering four
subsections. For each subsection, write flowing prose — no bullet points.

### Subsection 1: Mechanistic Interpretability and Sparse Autoencoders (~150 words)
Cover: Cunningham et al. (2023), Bricken et al. (2023), Gao et al. (2024),
HypotheSAEs (Movva et al., 2025), the interpretable embeddings paper (2512.10092).
Position: SAEs are an established tool for LLM interpretability; this work
extends the paradigm to tabular foundation models for the first time.

### Subsection 2: Interpretability of TabPFN (~150 words)
Cover: Rundel et al. (2024) on IML for TabPFN, Gupta et al. (2026) on
mechanistic probing, the PriorLabs extensions repo.
Position: Existing interpretability for TabPFN is post-hoc (Shapley) or
limited to toy arithmetic tasks. This work provides the first SAE-based
representation analysis on real datasets.

### Subsection 3: Interpretable Tabular Deep Learning (~150 words)
Cover: XNNTab (2025), InterpreTabNet (Si et al., ICML 2024), ProtoGate
(Jiang et al., ICML 2024), TabNet (Arik & Pfister, 2021).
Position: XNNTab applies SAEs to trained per-dataset MLPs; our work
applies a universal SAE post-hoc to a pretrained foundation model,
enabling cross-dataset universality analysis and inference-time intervention.

### Subsection 4: Spurious Correlations and OOD Robustness (~200 words)
Cover: ICL susceptibility to spurious correlations (Zhang et al., 2024),
Drift-Resilient TabPFN (NeurIPS 2024), SFP (Wang et al., 2024), GroupDRO
(Sagawa et al., 2020), TableShift benchmark.
Position: Prior spurious feature methods require training-time intervention
or group labels. Our method is post-hoc, inference-time, requires no group
labels, and produces interpretable hypothesis strings explaining *what* was
masked and *why*.

## Format Requirements
- Use \citep{} style citations (BibTeX keys to be filled in by human)
- No bold, no bullet points, plain academic prose
- End with a one-sentence bridge to the method section

## Output
Plain text draft, ready to paste into LaTeX.

---

# Task L — Method Section

## Agent Role
You are an academic writing agent. Your job is to draft the method section
describing the full pipeline clearly and precisely.

## Inputs
- `tabpfn_sae_interpretability.md` (the proposal doc with full pipeline)
- Experimental results from Tasks D and E (summary numbers)
- Target: AAAI 2027, ~1200 words for method section

## Instructions

Draft a method section with the following subsections. Write in third person
("We train...", "The SAE encodes..."). Precise and concise — no hand-waving.

### Subsection 1: Overview (~100 words)
One paragraph giving the bird's-eye view of the four-step pipeline:
(1) representation extraction, (2) SAE training, (3) hypothesis generation,
(4) spurious neuron identification and masking.
Include a forward reference to the figure: "Figure 1 illustrates the pipeline."
(Figure description: input tabular dataset → TabPFN forward pass → layer 11
representation → SAE encoder → sparse neuron activations → Lasso selection
→ hypothesis strings → masking → OOD prediction.)

### Subsection 2: TabPFN Representation Extraction (~150 words)
Describe: hook-based extraction at layer 11, support set construction,
batched query processing. Note: representations are corpus-normalized.

### Subsection 3: Sparse Autoencoder Architecture and Training (~250 words)
Describe: TopK SAE architecture (encoder, TopK activation, decoder),
training objective (reconstruction loss only, no auxiliary penalty),
decoder normalization, dead neuron resampling. Include the key equation:
$$\hat{e} = W_{dec} \cdot \text{TopK}_k(W_{enc} \cdot e + b_{enc}) + b_{dec}$$
Training corpus construction (pooling representations across datasets).

### Subsection 4: Programmatic Hypothesis Generation (~200 words)
Describe: z-score characterization of top-activating rows, feature ranking
by contrast score, directionality determination, monosemanticity score,
clean/diffuse classification. Give one concrete example hypothesis.
Brief note on LLM fallback for diffuse neurons.

### Subsection 5: Spurious Neuron Identification and Masking (~250 words)
Describe: Lasso-based neuron selection, cross-dataset inconsistency score
(with equation), masking procedure (zero activations → decode → re-classify),
threshold sweep.
Include the inconsistency score equation:
$$\text{inconsistency}(n) = 1 - \frac{H(\mathbf{f}_n)}{\log N}$$
where $H$ is entropy and $\mathbf{f}_n$ is the vector of per-dataset
activation frequencies for neuron $n$.

### Subsection 6: Baseline and Oracle Conditions (~100 words)
Describe: TabPFN no masking (baseline), oracle masking (mask only true
spurious neuron — upper bound), and the proposed method.

## Output
LaTeX-ready text with equations, subsection headers, and \citep{} references.

---

# Task M — Results Section

## Agent Role
You are an academic writing agent. Your job is to draft the results section,
translating experimental outputs into clear academic prose with appropriate
hedging and precise claims.

## Inputs
- `results/task_d/diagnostics_report.md`
- `results/task_f/task_f_report.md`
- `results/task_g/task_g_report.md`
- `results/task_h/task_h_report.md`
- `results/task_i/task_i_report.md`
- `results/task_j/task_j_report.md`
- Actual numbers from the CSV result files (agent must read them)

## Instructions

Draft a results section of ~1000 words covering four subsections.
**Use actual numbers from the result files — do not invent placeholders.**
If a number is not yet available, write "[RESULT PENDING]" rather than guessing.

### Subsection 1: SAE Training Quality (~150 words)
Report: reconstruction R², mean L0, fraction of dead neurons. Compare to
acceptance thresholds. State what fraction of neurons are "clean" vs. "diffuse".
Sample 2–3 specific neuron hypotheses as concrete examples of what was learned.

### Subsection 2: Hypothesis Accuracy on Synthetic Benchmark (~250 words)
Report from Task F: mean precision, recall, F1 overall.
Table: precision/recall broken down by spurious_correlation (0.5, 0.7, 0.9)
— this is the most informative breakdown.
Key finding: does the spurious feature get selected less often than causal
features? State the spurious_selection_rate vs. causal recall comparison.

### Subsection 3: OOD Improvement via Masking (~350 words)
Report from Task G: this is the **primary result**.
- Mean OOD accuracy improvement at best threshold
- Mean ID accuracy degradation at same threshold
- ID/OOD trade-off curve description (reference Figure 2)
- Oracle comparison: how close to oracle does the method get?
- Breakdown by spurious_correlation: does higher ρ → more improvement?
- Fraction of instances where the true spurious neuron was masked

Also report Task J (real data) here or in a separate paragraph:
- OOD improvement on TableShift datasets
- Compare to published baselines (with explicit citation that numbers are
  from those papers, not rerun)

### Subsection 4: Neuron Universality and LLM Comparison (~200 words)
From Task H: how many universal neurons, what types, example hypotheses.
From Task I: programmatic vs. LLM agreement rate on clean neurons,
examples of diffuse neurons where LLM provided additional insight.

## Format Requirements
- Present tense for results ("the method achieves...", not "achieved")
- All tables described as "Table X" — actual LaTeX tables to be formatted
  by the human author
- All figures described as "Figure X" with caption text provided
- No overclaiming: if OOD improvement is modest (1–2%), say "modest improvement"
  not "significant improvement" unless p < 0.05 is confirmed

## Output
LaTeX-ready prose. Tables described in plain text (human formats them).
Figure captions provided as plain text (human creates figures from result files).
