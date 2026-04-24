# TabPFN SAE Interpretability — Agent Execution Plan

## Project Goal

Train a sparse autoencoder (SAE) on TabPFN's internal representations to generate
interpretable hypotheses about what drives predictions (e.g., "feature 3 is 2.1σ
above its column mean"), then use those hypotheses to identify and mask spurious
neurons — improving out-of-distribution generalization.

## Repository Layout

```
tabpfn_sae/
├── data/                    # Raw and processed datasets
│   ├── openml/              # Downloaded OpenML datasets
│   ├── representations/     # Extracted TabPFN representations (HDF5)
│   └── synthetic/           # Synthetic spurious correlation benchmarks
├── models/                  # Trained SAE checkpoints
├── results/                 # Experiment outputs (JSON/CSV/figures)
├── src/
│   ├── data/                # Tasks A, B, C
│   ├── sae/                 # Task D
│   ├── interpret/           # Tasks E, I
│   └── experiments/         # Tasks F, G, H, J
├── tests/                   # One test file per task
├── validate.py              # Master acceptance criteria checker
└── configs/                 # YAML configs for each task
```

## Phase Overview & Dependencies

```
Phase 1 (parallel):   A ──┐
                      B ──┼──► Phase 2: D ──► E ──► [HUMAN GATE]
                      C ──┘                              │
                                                         ▼
Phase 3 (parallel):                          F ◄─────────┤
                                             G ◄─────────┤
                                             H ◄─────────┘
                                                         │
                                             [HUMAN GATE]│
                                                         ▼
Phase 4 (parallel):                          I ◄─────────┤
                                             J ◄─────────┘
                                                         │
Phase 5 (parallel):                   K, L, M ◄──────────┘
```

## Human Gates

There are two mandatory human review points. **Do not proceed past these without
explicit sign-off.**

### Gate 1 (after Task E)
- Review the `results/gate1_neuron_review.html` report
- Manually inspect 50 randomly sampled neurons
- Confirm that hypothesis strings match visible patterns in activating rows
- Decision: proceed / diagnose SAE training / adjust hyperparameters

### Gate 2 (after Tasks F, G, H)
- Review `results/gate2_experiment_summary.md`
- Confirm OOD improvement from masking is real (not noise)
- Confirm hypothesis precision/recall meets threshold
- Decision: proceed to real data / adjust spuriousness criterion

## Global Dependencies

```
python >= 3.10
torch >= 2.1
tabpfn >= 2.0          # pip install tabpfn
openml >= 0.14
h5py
scikit-learn
pandas
numpy
matplotlib
seaborn
openai                 # Task I only
tqdm
pytest
pyyaml
```

Install: `pip install -r requirements.txt`

## Running a Task

Each task has a single entry point:
```bash
python -m src.data.task_a          # Task A
python -m src.data.task_b          # Task B
# etc.
python validate.py --task A        # Check acceptance criteria for Task A
```

## Config Files

Each task reads from `configs/task_X.yaml`. All paths, hyperparameters, and
thresholds are set there — never hardcoded in source files.
