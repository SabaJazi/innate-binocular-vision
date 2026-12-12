# Biologically Plausible Modeling of Spontaneous Neural Activity in Visual Development

A computational neuroscience and computer vision framework investigating how **spontaneous neural activity** during early visual development shapes binocular receptive fields in the primary visual cortex (V1) and supports **stereo depth perception**.

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ICA%20%26%20Decomposition-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Scientific%20Computing-013243?style=flat&logo=numpy&logoColor=white)

---

## Overview

Before eye opening, structured waves of spontaneous activity propagate across the developing retina and lateral geniculate nucleus (LGN). This repository models how efficient coding principles can extract functional binocular representations from these pre-visual activity patterns without external visual supervision:

- **Spontaneous Activity Simulation:** Generates correlated binocular activity patterns mimicking early developmental LGN/retinal wave dynamics.
- **Efficient Coding via ICA:** Applies Independent Component Analysis (ICA) to simulated binocular patches to learn sparse, statistically independent basis functions.
- **Binocular Receptive Field Analysis:** Characterizes emergent Gabor-like V1 simple-cell receptive fields, phase/position disparities, and ocular dominance distributions.
- **Depth Reconstruction Benchmark:** Evaluates the functional utility of the learned binocular filters on downstream stereo disparity estimation and depth reconstruction tasks.

---

## Methodology & Pipeline

![Model Pipeline](assets/pipeline.png)

1. **Binocular Patch Generation:** Simulates spatiotemporal correlations across left and right input channels under controlled inter-ocular correlation and wave parameters.
2. **Dimensionality Reduction & Whitening:** Applies Principal Component Analysis (PCA) whitening to decorrelate second-order statistics prior to sparse decomposition.
3. **Independent Component Analysis (ICA):** Uses FastICA (`scikit-learn`) to recover maximally independent binocular spatial filters $\mathbf{W}$.
4. **Disparity & Depth Evaluation:** Fits 2D Gabor functions to left/right filter pairs to quantify binocular disparity tuning and benchmarks depth reconstruction accuracy on stereo test pairs.

## Key Results

![Learned Receptive Fields](assets/receptive_fields.png)

- **Emergent V1 Tuning:** Learned filters exhibit localized, oriented, bandpass Gabor-like structures matching biological V1 simple cells.

---

## Quick Start (First Clone)

### 1. Clone and enter the repository

```bash
git clone <your-repo-url>
cd innate-binocular-vision
```

### 2. Create a virtual environment and install dependencies

Linux/macOS:

```bash
python3 -m venv .venv && ./.venv/bin/python -m pip install -r requirements.txt
```

If this fails on Debian/Ubuntu with an ensurepip or venv error, install the system package first:

```bash
sudo apt-get update && sudo apt-get install -y python3.12-venv
```

Windows (PowerShell):

```powershell
py -m venv .venv; .\.venv\Scripts\python -m pip install -r requirements.txt
```

## VS Code Task (One Click Setup)

A setup task is already included in [.vscode/tasks.json](.vscode/tasks.json).

In VS Code:
1. Open the Command Palette using View > Command Palette, or press F1.
2. Run Tasks: Run Task.
3. Choose Setup venv from requirements.

If the task does not appear, make sure the repository folder is opened as a VS Code workspace and reload the window once.

## Run the Project

### Option A: Run the experiment workload script

```bash
./.venv/bin/python 4-exp.py
```

### Generate experiment JSON

```bash
./.venv/bin/python 2-create_exp_local.py -la 0.05 0.5 5 -lr 1 4 4 -lp 0.1 1 5 -lt 1 10 10
```

### Option C: Use the parameter CLI helper

```bash
./.venv/bin/python 1-parameter_input.py
  -la 0.05 0.5 5 -lr 1 4 4 -lp 0.1 1 5 -lt 1 10 10
```

### Run workload

```bash
./.venv/bin/python 4-exp.py --experiment-file experiment1.json --output workload_results.json
```

### Clean generated files

```bash
./.venv/bin/python clean_experiment_files.py --dry-run
./.venv/bin/python clean_experiment_files.py
```

## LGN Visuals

Pipeline overview:

![LGN pipeline overview](lgn_pipeline_overview.png)

Internal detail:

![LGN internal detail](lgn_internal_detail.png)

## Notes

- The project imports code from [3-ibv.py](3-ibv.py).
- Dependencies are listed in [requirements.txt](requirements.txt).
- The virtual environment folder .venv is ignored by git via [.gitignore](.gitignore).
- Scripts are now CLI-first and use portable paths for Linux/macOS/Windows.

## Troubleshooting

### ModuleNotFoundError: No module named PIL (or numpy/scipy/sklearn/etc.)

This means dependencies are not installed in the active virtual environment.

Linux/macOS:

```bash
python3 -m venv .venv && ./.venv/bin/python -m pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
py -m venv .venv; .\.venv\Scripts\python -m pip install -r requirements.txt
```

### pip is missing in the virtual environment

If you see an error like pip not installed, bootstrap pip and retry:

Linux/macOS:

```bash
./.venv/bin/python -m ensurepip --upgrade && ./.venv/bin/python -m pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
.\.venv\Scripts\python -m ensurepip --upgrade; .\.venv\Scripts\python -m pip install -r requirements.txt
```

### Virtual environment creation fails with ensurepip is not available

On Debian/Ubuntu, install the venv package first, then rerun the setup command:

```bash
sudo apt-get update && sudo apt-get install -y python3.12-venv
```

If your distro uses a different Python version package, the package may be named `python3-venv` instead.

### python command not found

Use python3 (Linux/macOS) or py (Windows) instead of python.

### Verify imports after setup

Linux/macOS:

```bash
./.venv/bin/python -c "import importlib.util, pathlib; p = pathlib.Path('3-ibv.py').resolve(); s = importlib.util.spec_from_file_location('ibv', p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); print(m.__file__)"
```

Windows (PowerShell):

```powershell
.\.venv\Scripts\python -c "import importlib.util, pathlib; p = pathlib.Path('3-ibv.py').resolve(); s = importlib.util.spec_from_file_location('ibv', p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); print(m.__file__)"
```

If successful, this prints the path to [3-ibv.py](3-ibv.py).
