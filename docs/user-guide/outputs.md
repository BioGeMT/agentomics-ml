# Understanding Outputs

After a run completes, results are saved to `outputs/<agent_id>/`.

## Output Structure

```
outputs/<agent_id>/
├── best_iteration_snapshot/           # Best iteration snapshot
│   ├── model_training/
│   │   ├── train.py          # Training script
│   │   └── training_artifacts/
│   ├── model_inference/
│   │   └── inference.py      # Inference script
│   ├── validation_evaluation/
│   │   ├── eval_predictions_train.csv
│   │   ├── eval_predictions_validation.csv
│   │   └── output.json
│   └── runtime_info/
│       ├── iteration_metadata.json
│       ├── environment.yml
│       └── environment.tar.gz         # Present in full export mode
├── run/                      # All iterations + shared run state
│   ├── shared/
│   │   ├── config.json
│   │   ├── dataset_metadata.json
│   │   ├── splits/
│   │   └── fetched_papers/    # PDFs downloaded by paper_fetch, when used
│   ├── iteration_0/
│   ├── iteration_1/
│   └── ...
├── reports/
│   ├── all_iterations.md
│   ├── all_iterations.pdf
│   ├── best_iteration.md
│   ├── best_iteration.pdf
│   ├── markdown/
│   │   ├── iteration_0.md
│   │   ├── iteration_1.md
│   │   └── ...
│   └── pdf/
│       ├── iteration_0.pdf
│       ├── iteration_1.pdf
│       └── plots/
├── logs/                     # Logs and metrics
└── README.md                 # Run summary
```

## best_iteration_snapshot

The most important directory - contains the best-performing iteration's artifacts.

| File | Description |
|------|-------------|
| `model_inference/inference.py` | Script to run predictions |
| `model_training/train.py` | Script that trained the model |
| `model_training/training_artifacts/` | Trained model files (format varies) |
| `runtime_info/iteration_metadata.json` | Which iteration produced the snapshot |
| `runtime_info/environment.yml` | Portable definition of the Conda environment used |
| `runtime_info/environment.tar.gz` | Packed environment for fast container-local restoration in `full` mode |
| `eval_predictions_test.csv` | Best-model predictions for the optional test split (`.jsonl` for conditional generation) |
| `eval_predictions_test.numeric_labels.csv` | Numeric test labels used for metrics and plots (classification and regression) |
| `eval_predictions_test.metrics.json` | Metrics for the optional test split |

Multiple held-out test sets are also supported. Each uses its directory name in
place of `test` in the filenames above. See
[Evaluating on Held-out Test Sets](../how-it-works/evaluation.md#evaluating-on-held-out-test-sets).

### Using the Best Model

```bash
agentomics-inference --agent-dir outputs/<agent_id> --input data/input --output predictions.csv
```

## Iteration Directories

`run/shared/dataset_metadata.json` stores the resolved dataset preparation
metadata. Forks reuse it so task type, label mapping, and the CSV label column
are not requested again.

Each iteration's files are preserved under `run/iteration_N/`:

```
run/iteration_N/
├── model_training/
│   ├── train.py
│   └── training_artifacts/
├── model_inference/
│   └── inference.py
├── runtime_info/
│   ├── environment.yml
│   ├── iteration_metadata.json
│   └── iteration_state.json
└── ...                       # Other iteration artifacts
```

## Fetched Papers

`outputs/<agent_id>/run/shared/fetched_papers/` folder contains the papers fetched by the agent during the run.

## Reports

`reports/all_iterations.md` and `reports/all_iterations.pdf` show each iteration's
approach, validation score and sample count, direction-aware change on comparable
splits, and best status. Test metrics include sample counts for the best iteration.
The split column labels the first train/validation partition as **Initial split**;
later partitions are labeled **Revised split N** when the split changes.
The reports also graph train and validation metrics across iterations; lines stop
when the data split changes, and held-out test scores appear only for the best
iteration. Other details are in each iteration's report.

`reports/best_iteration.md` and `reports/best_iteration.pdf` are copies of the
selected iteration's reports and provide stable paths to the final result.

### Iteration Reports

`reports/markdown/iteration_N.md` - Summary of each iteration:

- Data exploration findings
- Model architecture chosen
- Training details
- Validation metrics

### PDF Reports

`reports/pdf/iteration_N.pdf` - PDF report per iteration, including train and
validation metrics and plots. Held-out test metrics and plots appear in the
selected best iteration's report when available. Plots are also saved in
`reports/pdf/plots/`, including `all_iterations_metrics.png`.

## Metrics

Metrics are tracked for each iteration:

Metrics depend on the selected validation metric and task type. See
`agentomics-run --list-metrics` for the current list.

## Where Outputs Are Stored

The agent writes directly to the run workspace as it works — there is no
separate staging area or temporary volume:

- The host workspace defaults to `outputs/<agent_id>/` and is mounted at
  `/workspace` in the container.
- Dataset preparation directories may exist there while the run is active, but
  they are removed after test evaluation and reporting. Exact versioned splits
  remain under `run/shared/splits/`.

## W&B Logging

If W&B is configured, you'll also find:

- Experiment tracking at wandb.ai
- Agent traces with Weave
- Metric plots and comparisons
- Artifact versioning

The `architectures` table records each iteration's planned architecture, training-reported architecture, and status.

See [Environment Variables](../configuration/environment.md) for W&B setup.

## Reproducing Results

To reproduce a run:

1. Use the same dataset
2. Use the same model and parameters
3. Set the same random seed (if applicable)

The `model_training/train.py` and `model_inference/inference.py` scripts contain all logic needed to reproduce the model.

## Cleaning Up

Remove old runs:

```bash
# Remove specific run
rm -rf outputs/<agent_id>

# Remove all runs (careful!)
rm -rf outputs/*
```

## Next Steps

- [Running Inference](inference.md) - Use your trained model
- [Workspace Structure](../reference/workspace-structure.md) - Detailed workspace layout
- [Metrics](../reference/metrics.md) - All available metrics
