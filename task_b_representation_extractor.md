# Task B — TabPFN Representation Extractor

## Agent Role
You are an ML engineering agent. Your job is to run TabPFN forward passes on
every dataset in the corpus and save the internal layer representations for
each row. These representations are the input to SAE training in Task D.

## Objective
Extract per-row representations from TabPFN's transformer at multiple layers
for all datasets in the manifest. Save to an HDF5 file with a consistent
indexing scheme. Run a sanity probe to confirm the representations are
informative.

## Inputs
- `data/openml/manifest.csv` (from Task A)
- `data/openml/{dataset_id}.parquet` (from Task A)
- Config: `configs/task_b.yaml`

## Config Specification (`configs/task_b.yaml`)
```yaml
manifest_path: data/openml/manifest.csv
parquet_dir: data/openml
output_hdf5: data/representations/representations.h5
layers_to_extract: [6, 8, 10, 11]   # 0-indexed transformer layers
primary_layer: 11                    # Penultimate layer — used for SAE
max_support_rows: 512                # Max context window size for TabPFN
batch_size: 64                       # Rows per TabPFN forward pass (query batch)
device: cuda                         # or cpu
random_seed: 42
probe_n_datasets: 50                 # Datasets used for validation probe
```

## Implementation Steps

### Step 1 — Load TabPFN with hooks
```python
from tabpfn import TabPFNClassifier
import torch

# Instantiate TabPFN
model = TabPFNClassifier(device=device)

# Register forward hooks to capture intermediate layer activations
# Target: the output of the transformer block at each layer in layers_to_extract
# Hook should capture shape: (n_query_rows, hidden_dim)
activations = {}
def make_hook(layer_idx):
    def hook(module, input, output):
        activations[layer_idx] = output.detach().cpu()
    return hook

# Register hooks on model.transformer.layers[i] for i in layers_to_extract
```

Note: TabPFN's architecture may vary by version. Inspect `model.model` or
`model.transformer` to find the correct layer names. Use named_modules() to
identify the right hook points. The target is the per-row representation
*after* the attention + MLP block at each layer depth.

### Step 2 — Extract representations for each dataset
For each dataset in manifest.csv:
1. Load parquet, separate train (split=0) and test (split=1)
2. Subsample support set: if n_train > max_support_rows, take a stratified
   random sample of max_support_rows rows as the context
3. Use all test rows as query rows (batched in groups of batch_size)
4. For each query batch:
   a. Call TabPFN forward pass with (support_X, support_y, query_X)
   b. Hooks capture activations at each layer
   c. Save captured representations — shape (batch_size, hidden_dim)
5. Concatenate all query batches → shape (n_test, hidden_dim) per layer

### Step 3 — Save to HDF5
Structure of `representations.h5`:
```
/dataset_{dataset_id}/
    layer_{layer_idx}/          # e.g., layer_11/
        representations         # float32, shape (n_test, hidden_dim)
        row_indices             # int32, original row indices in parquet
        labels                  # int32, true class labels
    metadata/
        dataset_id              # int
        n_test                  # int
        n_support_used          # int (may be < n_train if subsampled)
        hidden_dim              # int
        tabpfn_version          # str
```

Use `h5py` with compression (`gzip`, level 4) to keep file size manageable.

### Step 4 — Sanity probe
After extraction, run a quick linear probe validation:
- For each of `probe_n_datasets` randomly sampled datasets:
  - Load layer_11 representations for train and test rows
  - Note: for this probe, also extract train row reps (modify Step 2 to
    optionally capture support row representations too)
  - Fit LogisticRegression(max_iter=200) on train reps, evaluate on test reps
- Save probe accuracies to `results/task_b_probe_accuracies.csv`
- Compute mean probe accuracy across probe datasets

## Output Files
```
data/representations/
└── representations.h5         # Main output

results/
└── task_b_probe_accuracies.csv  # dataset_id, probe_accuracy, n_classes,
                                  #   majority_class_accuracy (baseline)
```

## Acceptance Criteria (checked by `validate.py --task B`)
- [ ] representations.h5 exists and is not corrupted (h5py can open it)
- [ ] HDF5 contains entries for >= 90% of datasets in manifest.csv
- [ ] Every dataset entry has layer_11 representations
- [ ] Representation shape is (n_test, hidden_dim) for each dataset,
      where hidden_dim is consistent across all datasets
- [ ] No NaN or Inf values in any representation matrix
- [ ] Mean probe accuracy across probe datasets exceeds majority-class
      baseline by at least 0.10 (i.e., representations are informative)
- [ ] task_b_probe_accuracies.csv exists with >= probe_n_datasets rows

## Performance Notes
- This is the most compute-intensive task. On GPU, expect ~2–5 seconds
  per dataset. On CPU, ~30–60 seconds per dataset.
- For 500 datasets: ~30 min GPU, ~6 hrs CPU. Use GPU if available.
- If interrupted, implement checkpointing: skip datasets already in HDF5.

## Error Handling
- If TabPFN fails on a dataset (e.g., too few classes, too few samples),
  log the error and skip — do not crash
- If GPU OOM, reduce batch_size by half and retry
- Always verify the hook captured the right shape before writing to HDF5

## Critical Implementation Note
TabPFN processes the entire context (support + query) in one forward pass.
The representations you want are for the QUERY rows only, not the support
rows. Verify you are indexing the correct rows from the transformer output.
The typical TabPFN architecture places support tokens first, then query
tokens — confirm this by checking the model source.
