# Agent Prompts — Ready to Use with Claude Code

Copy each block verbatim into a Claude Code session.
Each prompt is self-contained and references the spec file.

---

## TASK A PROMPT

```
Read the file `phase1/task_a_dataset_corpus.md` in full before writing any code.

Your job is to implement Task A: download and standardize a corpus of tabular
classification datasets from OpenML.

Requirements:
- Follow the spec exactly, including output file formats and column names
- Implement error handling as described (retry logic, per-dataset failure logging)
- After implementation, run `python validate.py --task A` and fix any failures
- Do not proceed until validate.py reports Task A: PASS

Start by reading the spec file, then create:
  src/data/task_a.py
  configs/task_a.yaml

Run with: python -m src.data.task_a
```

---

## TASK B PROMPT

```
Read the file `phase1/task_b_representation_extractor.md` in full before writing any code.

Prerequisite: Task A must be complete (validate.py --task A passes).

Your job is to implement Task B: extract TabPFN internal representations
for all datasets in the corpus.

Critical implementation note from the spec: verify you are extracting
representations for QUERY rows only, not support rows. Check the TabPFN
source to confirm token ordering before implementing hooks.

After implementation, run `python validate.py --task B` and fix any failures.

Create:
  src/data/task_b.py
  configs/task_b.yaml
```

---

## TASK C PROMPT

```
Read the file `phase1/task_c_synthetic_benchmark.md` in full before writing any code.

This task is independent and can run in parallel with Tasks A and B.

Your job is to implement the synthetic spurious correlation benchmark generator.
The DGP specification in the spec file must be followed exactly — the ground
truth feature labels depend on the column ordering.

After implementation, run `python validate.py --task C` and fix any failures.
Pay particular attention to the empirical correlation checks — these are
the most important acceptance criteria.

Create:
  src/data/task_c.py
  configs/task_c.yaml
```

---

## TASK D PROMPT

```
Read the file `phase2/task_d_sae_training.md` in full before writing any code.

Prerequisites: Tasks A and B must be complete.

Your job is to implement SAE training on the TabPFN representation corpus.
The architecture spec (TopK SAE with decoder normalization) must be followed
exactly. Do not substitute a different SAE variant.

Key implementation requirements:
1. Decoder weight normalization after every gradient step (not just at init)
2. Dead neuron resampling as described
3. Save top-20 activating rows per neuron to JSON files after training

After training, run `python validate.py --task D`. If R² < 0.80, try the
troubleshooting steps in the spec (lower k, higher expansion factor) before
reporting failure.

Create:
  src/sae/model.py         (SAE architecture)
  src/sae/train.py         (training loop)
  src/sae/task_d.py        (main entry point)
  configs/task_d.yaml
```

---

## TASK E PROMPT

```
Read the file `phase2/task_e_neuron_interpretation.md` in full before writing any code.

Prerequisites: Tasks A and D must be complete.

Your job is to implement programmatic neuron interpretation and generate
the human review HTML report for Gate 1.

The HTML report is the most important output — a human will use it to decide
whether to proceed. Make it genuinely readable with proper layout.
Each of the 50 sampled neurons should show: hypothesis string, quality label,
monosemanticity score, a table of top-5 activating rows with z-scores
(top feature highlighted), and a bar chart of mean |z-score| by feature.

After implementation, run `python validate.py --task E`.

Create:
  src/interpret/task_e.py
  src/interpret/hypothesis.py  (hypothesis generation logic)
  src/interpret/report.py      (HTML report generation)
  configs/task_e.yaml

STOP after validate.py passes and wait for human review of the HTML report
before proceeding to Phase 3.
```

---

## TASK F PROMPT

```
Read tasks_f_g_h_experiments.md and find the Task F section.
Read it in full before writing any code.

Prerequisites: Tasks B, C, D, E must be complete. Human Gate 1 must be passed.

Your job is to evaluate hypothesis accuracy on the synthetic benchmark
with known ground-truth feature labels.

The key evaluation metric is: do Lasso-selected neurons point to causal
features more than spurious features? Implement the precision/recall
computation exactly as described.

Run `python validate.py --task F` and fix failures.

Create:
  src/experiments/task_f.py
  configs/task_f.yaml
```

---

## TASK G PROMPT

```
Read tasks_f_g_h_experiments.md and find the Task G section.
Read it in full before writing any code.

Prerequisites: Same as Task F.

Your job is to implement the spurious neuron masking experiment.
This is the primary result of the paper — implement it carefully.

The most architecturally complex part is Step 3 (mask and predict).
Read the design note in the spec about two implementation options
and document which you chose and why.

Also: the per-dataset neuron frequency computation is needed here
and in Task H. Compute it once and save to the HDF5 file specified
in the spec so Task H can reuse it.

Run `python validate.py --task G` and fix failures.

Create:
  src/experiments/task_g.py
  configs/task_g.yaml
```

---

## TASK H PROMPT

```
Read tasks_f_g_h_experiments.md and find the Task H section.
Read it in full before writing any code.

Prerequisites: Tasks D, E, G must be complete (need per-dataset neuron freq).

Your job is to analyze cross-dataset neuron universality and produce
the universality heatmap.

The heatmap should be a proper publication-quality figure with:
- Readable axis labels
- Color scale labeled (activation frequency)
- Top 100 neurons by universality on y-axis
- Domain tags on x-axis
- Neurons sorted by universality score (most universal at top)

Run `python validate.py --task H` and fix failures.

Create:
  src/experiments/task_h.py
  configs/task_h.yaml
```

---

## TASK I PROMPT

```
Read phase4/tasks_i_j_extensions.md and find the Task I section.
Read it in full before writing any code.

Prerequisites: Tasks D and E must be complete. Human Gate 2 must be passed.

Your job is to implement LLM-based neuron interpretation using the OpenAI API.

Important:
- Cache all API responses to disk to avoid re-querying
- Implement rate limiting (50 req/min)
- Use gpt-4o-mini to control costs
- The OPENAI_API_KEY must be set as an environment variable

Run `python validate.py --task I` and fix failures.

Create:
  src/interpret/task_i.py
  src/interpret/llm_interpreter.py
  configs/task_i.yaml
```

---

## TASK J PROMPT

```
Read phase4/tasks_i_j_extensions.md and find the Task J section.
Read it in full before writing any code.

Prerequisites: Tasks B, D, E, G must be complete. Human Gate 2 must be passed.

Your job is to run the masking pipeline on real TableShift distribution-shift
datasets. If TableShift fails to install, use the fallback OpenML datasets
specified in the spec.

Important: clearly distinguish between numbers you computed vs. numbers
copied from published papers in the report.

Run `python validate.py --task J` and fix failures.

Create:
  src/experiments/task_j.py
  configs/task_j.yaml
```

---

## TASKS K, L, M WRITING PROMPT

```
Read the full file phase5/tasks_k_l_m_writing.md before writing anything.

Also read these context documents in this order:
1. tabpfn_sae_literature_review.md
2. tabpfn_sae_interpretability.md (the proposal)
3. results/task_d/diagnostics_report.md
4. results/task_f/task_f_report.md
5. results/task_g/task_g_report.md
6. results/task_h/task_h_report.md
7. results/task_i/task_i_report.md
8. results/task_j/task_j_report.md

Then draft all three sections (K: related work, L: method, M: results)
in a single session to ensure consistency. Output each as a separate
clearly labeled LaTeX text block.

IMPORTANT:
- Use actual numbers from the result files for Task M
- Write [RESULT PENDING] if a number is not available yet
- Do not hallucinate results
- Use \citep{} for all citations with descriptive keys
  (e.g., \citep{movva2025hypothesaes}, \citep{xnntab2025})
```
