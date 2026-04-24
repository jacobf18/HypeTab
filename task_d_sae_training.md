# Task D — Sparse Autoencoder Training

## Agent Role
You are an ML engineering agent. Your job is to train a sparse autoencoder
(SAE) on the corpus of TabPFN representations extracted in Task B. The SAE
should learn to decompose dense, polysemantic representations into sparse,
monosemantic directions (neurons). Quality of the SAE directly determines
the quality of all downstream experiments.

## Objective
Train a k-sparse SAE on the layer_11 representations from all datasets.
Produce a trained checkpoint, per-neuron activation statistics, and a
training diagnostics report. The SAE must meet reconstruction and sparsity
acceptance criteria before proceeding.

## Inputs
- `data/representations/representations.h5` (from Task B)
- `data/openml/manifest.csv` (from Task A)
- Config: `configs/task_d.yaml`

## Config Specification (`configs/task_d.yaml`)
```yaml
representations_path: data/representations/representations.h5
manifest_path: data/openml/manifest.csv
output_dir: models/sae
diagnostics_dir: results/task_d
primary_layer: 11

# SAE architecture
expansion_factor: 8     # hidden_dim = expansion_factor * input_dim
k_sparse: 20            # TopK: exactly k neurons active per forward pass

# Training
learning_rate: 1.0e-4
batch_size: 2048
n_epochs: 50
warmup_steps: 1000
weight_decay: 0.0
normalize_decoder: true  # L2-normalize decoder columns after each step

# Dead neuron handling
dead_neuron_threshold: 1.0e-4   # Fraction of batches neuron must fire in
dead_neuron_resampling_freq: 2500  # Steps between resampling checks

# Data
train_dataset_fraction: 0.85    # Fraction of datasets used for SAE training
val_dataset_fraction: 0.15      # Remaining datasets for validation
random_seed: 42

# Logging
log_every_n_steps: 100
save_every_n_epochs: 5
```

## Architecture

```python
import torch
import torch.nn as nn

class TopKSAE(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, k: int):
        super().__init__()
        self.encoder = nn.Linear(input_dim, hidden_dim, bias=True)
        self.decoder = nn.Linear(hidden_dim, input_dim, bias=True)
        self.k = k

        # Initialize decoder columns to unit norm
        nn.init.orthogonal_(self.decoder.weight)
        self._normalize_decoder()

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Returns sparse hidden activations via TopK."""
        pre_activations = self.encoder(x)
        activations = torch.relu(pre_activations)
        # TopK: keep only k largest activations, zero the rest
        topk_vals, topk_idx = torch.topk(activations, self.k, dim=-1)
        sparse_activations = torch.zeros_like(activations)
        sparse_activations.scatter_(-1, topk_idx, topk_vals)
        return sparse_activations

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor):
        z = self.encode(x)
        x_hat = self.decode(z)
        return x_hat, z

    def _normalize_decoder(self):
        """Constrain decoder columns to unit L2 norm."""
        with torch.no_grad():
            norms = self.decoder.weight.norm(dim=0, keepdim=True).clamp(min=1e-8)
            self.decoder.weight.div_(norms)
```

## Loss Function
```python
def sae_loss(x, x_hat, z):
    # Pure reconstruction loss — no auxiliary sparsity penalty needed
    # because TopK enforces exact sparsity
    reconstruction_loss = ((x - x_hat) ** 2).mean()
    return reconstruction_loss
```

## Data Loading
- Pool all representations from all training datasets into a single flat tensor
- Each sample is one row's representation vector (shape: hidden_dim)
- Shuffle at the dataset level first, then at the row level within each batch
- Normalize each representation to zero mean, unit variance across the corpus
  (compute corpus-level mean and std from training datasets, save for inference)
- Save normalization stats to `models/sae/corpus_normalization.json`

## Dead Neuron Resampling
Implement the resampling procedure from Bricken et al. (2023):
1. Every `dead_neuron_resampling_freq` steps, identify neurons that have
   not fired in more than `dead_neuron_threshold` fraction of recent batches
2. For each dead neuron:
   a. Sample a random training example with high reconstruction error
   b. Set that neuron's encoder weights to the reconstruction error vector,
      scaled to unit norm
   c. Set decoder weights to the same direction
3. Log how many neurons were resampled at each step

## Training Loop Requirements
- Save checkpoint every `save_every_n_epochs` epochs to `models/sae/epoch_{n}.pt`
- Save best checkpoint (lowest validation loss) to `models/sae/best.pt`
- Log every `log_every_n_steps` steps: loss, L0 (mean active neurons per row),
  fraction of dead neurons, fraction of neurons that fired this batch
- Save training curve to `results/task_d/training_curve.csv`

## Post-Training: Neuron Statistics
After training, compute per-neuron statistics across the full training corpus:
```
For each neuron i in [0, hidden_dim]:
  - activation_frequency: fraction of all rows where neuron i is active
  - mean_activation: mean activation value when active (> 0)
  - top_k_dataset_ids: the 10 datasets where neuron i fires most often
  - activation_count: total times neuron i fired across corpus
```
Save to `results/task_d/neuron_stats.csv`

Also compute and save the top-20 activating rows for each neuron:
```
results/task_d/top_activations/neuron_{i}.json
  {
    "neuron_id": i,
    "top_rows": [
      {
        "dataset_id": 123,
        "row_idx": 45,
        "activation_value": 2.31,
        "feature_values": {...},   # raw feature values from parquet
        "feature_zscores": {...}   # z-scores within that dataset
      },
      ...  # 20 entries
    ]
  }
```

## Output Files
```
models/sae/
├── best.pt                      # Best checkpoint (lowest val loss)
├── final.pt                     # Final epoch checkpoint
├── corpus_normalization.json    # Mean and std for input normalization
└── config.yaml                  # Copy of training config

results/task_d/
├── training_curve.csv           # step, train_loss, val_loss, L0, dead_frac
├── neuron_stats.csv             # Per-neuron statistics
├── diagnostics_report.md        # Human-readable summary (see below)
└── top_activations/
    └── neuron_{i}.json          # Top-20 activating rows per neuron
```

## Diagnostics Report (`diagnostics_report.md`)
Auto-generate a markdown report containing:
1. Final training and validation reconstruction loss
2. Mean L0 (should be ≈ k_sparse)
3. Fraction of dead neurons
4. Histogram of activation frequencies (binned)
5. Top-10 most and least frequently activating neurons with their IDs
6. Sample of 5 neurons with their top-3 activating rows (feature values)

## Acceptance Criteria (checked by `validate.py --task D`)
- [ ] models/sae/best.pt exists and loads without error
- [ ] Validation reconstruction loss R² > 0.80
  (R² = 1 - MSE(x, x_hat) / Var(x))
- [ ] Mean L0 is within [k_sparse - 2, k_sparse + 2] (≈ 20)
- [ ] Fraction of dead neurons < 0.05 (< 5%)
- [ ] Fraction of neurons firing in any given batch > 0.30
- [ ] neuron_stats.csv has exactly hidden_dim rows
- [ ] top_activations/ directory has hidden_dim JSON files
- [ ] Training curve shows decreasing loss (final loss < 2x initial loss)

## Implementation Notes
- hidden_dim = expansion_factor × input_dim. For TabPFN with typical
  hidden_dim ≈ 512, this gives SAE hidden_dim = 4096.
- The decoder weight normalization is critical — without it, neurons
  collapse to large-magnitude directions.
- If R² < 0.80 after full training, try: lower k (e.g., k=10), higher
  expansion_factor (e.g., 16), or more epochs. Log what you tried.
- Do not proceed to Task E until acceptance criteria are met.
