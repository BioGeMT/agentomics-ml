# Agentomics

[![Tests](https://github.com/BioGeMT/agentomics-ml/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/BioGeMT/agentomics-ml/actions/workflows/tests.yml)
[![Desktop app](https://github.com/BioGeMT/agentomics-ml/actions/workflows/desktop.yml/badge.svg)](https://github.com/BioGeMT/agentomics-ml/actions/workflows/desktop.yml)
[![Documentation](https://github.com/BioGeMT/agentomics-ml/actions/workflows/docs.yml/badge.svg?branch=main)](https://biogemt.github.io/agentomics-ml/)
[![PyPI version](https://img.shields.io/pypi/v/agentomics)](https://pypi.org/project/agentomics/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Agentomics autonomously develops supervised machine learning models for biomedical datasets. Give it a dataset and an optional description of the task; it experiments with models and training strategies, then produces a trained model, inference code, and reports of the results.

Use the **desktop app** to start a run and follow its progress, or use the **command-line interface** for terminal-based workflows.

[Documentation](https://biogemt.github.io/agentomics-ml/) · [Paper](https://doi.org/10.1093/bioinformatics/btag250) · [Releases](https://github.com/BioGeMT/agentomics-ml/releases) · [Report an issue](https://github.com/BioGeMT/agentomics-ml/issues)

## Download the Desktop App

[![Download for Windows x64](https://img.shields.io/badge/Windows-x64-0078D4?style=for-the-badge)](https://github.com/BioGeMT/agentomics-ml/releases/latest/download/Agentomics-windows-x64.exe)
[![Download for macOS Apple silicon](https://img.shields.io/badge/macOS-Apple_silicon-000000?style=for-the-badge&logo=apple&logoColor=white)](https://github.com/BioGeMT/agentomics-ml/releases/latest/download/Agentomics-mac-arm64.dmg)
[![Download Linux AppImage x64](https://img.shields.io/badge/Linux-AppImage_x64-FCC624?style=for-the-badge&logo=linux&logoColor=black)](https://github.com/BioGeMT/agentomics-ml/releases/latest/download/Agentomics-linux-x86_64.AppImage)
[![Download Linux deb amd64](https://img.shields.io/badge/Linux-deb_amd64-A81D33?style=for-the-badge&logo=debian&logoColor=white)](https://github.com/BioGeMT/agentomics-ml/releases/latest/download/Agentomics-linux-amd64.deb)

The desktop app bundles the command-line interface, so a separate Python installation is not needed. [Docker](https://docs.docker.com/get-docker/) must be installed and running. On Windows, use Docker Desktop with Linux containers.

1. Download and install the app for your operating system.
2. Open **Settings** and connect Codex (ChatGPT) or OpenRouter.
3. Choose **New Run → Try an Example**, or select your own [prepared dataset folder](https://biogemt.github.io/agentomics-ml/user-guide/datasets/).
4. Set the number of iterations and select **Start Run**. Follow the agent's steps, code, and metrics as it works, then inspect the results in **Figures** and **Files**.

The first run downloads the Docker image. See the [release notes](https://github.com/BioGeMT/agentomics-ml/releases/latest) for the current installers and the [desktop app documentation](https://biogemt.github.io/agentomics-ml/developer/desktop-app/) for build and signing details.

## How It Works

1. **Provide a dataset.** Use folder-based training data, optional validation and test splits, and an optional task description or supplementary materials.
2. **Let Agentomics develop models.** It explores the data, builds representations, trains models, and evaluates them over successive iterations.
3. **Use the results.** Each run produces a trained model, inference and training scripts, and Markdown and PDF reports. An optional held-out test set is evaluated separately after model development.

<p align="center">
  <img src="https://raw.githubusercontent.com/BioGeMT/agentomics-ml/main/docs/assets/agentomics-overview.png" alt="Overview of the Agentomics model development workflow" width="70%">
</p>

Agentomics was presented at ISMB 2026 in Washington, DC, and published in *Bioinformatics*. The [paper](https://doi.org/10.1093/bioinformatics/btag250) reports results in protein engineering, drug discovery, and regulatory genomics, including comparisons with human-developed models.

## Command-Line Quick Start

Install [Docker](https://docs.docker.com/get-docker/) and Python 3.12 or newer, then install Agentomics:

```bash
pip install agentomics
```

Configure a supported provider. For example, on macOS or Linux, set an OpenRouter API key in your shell:

```bash
export OPENROUTER_API_KEY="your-api-key"
```

On Windows PowerShell:

```powershell
$env:OPENROUTER_API_KEY="your-api-key"
```

Download the breast cancer example dataset and start an interactive run:

```bash
agentomics-download-dataset --dataset breast_cancer
agentomics-run --dataset breast_cancer
```

The prompts let you select a model and run settings. Use `agentomics-download-dataset --list` to see other example datasets, `agentomics-run --list-models` to see available models, or `--cpu-only` to run without GPU acceleration.

CLI runs save results to `outputs/<agent_id>/`. See [Installation](https://biogemt.github.io/agentomics-ml/getting-started/installation/), [CLI Options](https://biogemt.github.io/agentomics-ml/configuration/cli-options/), and [Running Inference](https://biogemt.github.io/agentomics-ml/user-guide/inference/) for details.

### Model Providers

The command-line interface supports:

- **Codex (ChatGPT)** through your local `codex login`.
- **Provider API keys**, including OpenRouter, OpenAI, Anthropic, and configured OpenAI-compatible providers.
- **Local models through Ollama**, with a local Ollama server.

See [LLM Providers](https://biogemt.github.io/agentomics-ml/configuration/providers/) for authentication and configuration.

## Key Features

- **Classification and regression** with folder-based inputs, including tabular data, images, and sequences.
- **Live desktop view** of the agent's steps, tool calls, code, and metrics.
- **Docker execution** with read-only dataset mounts and a separate workspace for generated code and models.
- **Reusable results**, including training and inference scripts, trained models, and environment definitions.
- **Held-out test evaluation** in a separate container after model development; the agent cannot access the test set during development.
- **Supplementary materials**, such as dataset-specific papers, helper scripts, and foundation-model guidance. See [Preparing Datasets](https://biogemt.github.io/agentomics-ml/user-guide/datasets/#supplementary-optional).

## Run Output Structure Example

Each completed run is written to `outputs/<agent_id>/`. The key paths are:

```text
outputs/<agent_id>/
├── best_iteration_snapshot/
│   ├── model_training/
│   │   ├── train.py
│   │   └── training_artifacts/
│   ├── model_inference/
│   │   └── inference.py
│   └── runtime_info/
│       └── environment.yml
├── run/
│   ├── shared/
│   │   ├── config.json
│   │   └── splits/
│   └── iteration_*/
└── reports/
    ├── all_iterations.md
    ├── all_iterations.pdf
    ├── best_iteration.md
    ├── best_iteration.pdf
    ├── markdown/
    │   └── iteration_N.md
    └── pdf/
        ├── iteration_N.pdf
        └── plots/
            └── all_iterations_metrics.png
```

Use `best_iteration_snapshot/` for inference or re-training. `run/` keeps the
full iterative workspace, and `reports/` contains an all-iteration summary and
the detailed reports for each iteration.

## Contributing and Roadmap

Agentomics is in active development. Share bug reports and suggestions in [GitHub Issues](https://github.com/BioGeMT/agentomics-ml/issues), or read [CONTRIBUTING.md](CONTRIBUTING.md) to contribute. You can also [email us](mailto:martinekvlastimil95@gmail.com).

Planned features include:

- Better local model support and configuration
- Remote GPU support for GCP

## Citation

If you use **Agentomics** in your work, please cite:

Martinek *et al.* (2026).
*Agentomics: An Agentic System that Autonomously Develops Novel State-of-the-Art Solutions for Biomedical Machine Learning Tasks*.
*Bioinformatics*. [https://doi.org/10.1093/bioinformatics/btag250](https://doi.org/10.1093/bioinformatics/btag250)

## License

MIT. See [LICENSE](LICENSE).
