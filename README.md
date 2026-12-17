# TS-Edit

**Localized model editing for adversarially corrupted time-series forecasts**

TS-Edit is a research framework for diagnosing and repairing adversarial corruption in time-series foundation models (TSFMs). Instead of retraining the full model, TS-Edit follows a **localize-then-edit** procedure:

1. identify a temporal context segment whose corruption strongly changes the forecast;
2. causally trace that behavior through the transformer;
3. localize the feed-forward layer or layer band most associated with the corruption;
4. repair the forecast using ROME, Sequential ROME, or a TimesFM-adapted MEMIT editor; and
5. evaluate restoration together with collateral drift on clean inputs.

The current implementation uses **TimesFM 2.5-200M** and evaluates **FGSM, BIM, and PGD** attacks on **UCI Electricity**, **ETTh1**, and **Traffic**.
<!--
---

## Repository Layout

```text
anonymous-ts-edit/
├── README.md
├── electricity/
│   ├── electricity.ipynb
│   └── edit_lib.py
├── etth1/
│   ├── etth1.ipynb
│   └── edit_lib.py
└── traffic/
    ├── traffic.ipynb
    └── edit_lib.py
```

Each dataset directory also contains the cached state, figures, and serialized results from its executed experiment. The notebooks are the primary experiment entry points, while `edit_lib.py` contains the shared forecasting, attack, causal-tracing, editing, evaluation, and data-loading utilities.
-->
---

## Experimental Setup

### Forecasting backbone

Experiments use:

```text
google/timesfm-2.5-200m-pytorch
```

with the upstream PyTorch TimesFM implementation.

| Setting | Value |
|---|---:|
| Model | TimesFM 2.5-200M |
| Context length | 1024 |
| Forecast horizon | 128 |
| Patch size | 32 |
| Transformer blocks | 20 |

The code distinguishes between:

- a **differentiable internal PyTorch forecast path** used for attacks, causal tracing, and edit-target optimization; and
- the **configured TimesFM forecast path** used for reported post-edit evaluation when available.

This distinction is necessary because attacks and activation interventions require gradients and hooks, whereas final evaluation should reflect the configured TimesFM inference behavior.

### Datasets

**UCI Electricity**
- hourly aggregation of the ElectricityLoadDiagrams data;
- representative clients selected after filtering;
- `log1p` preprocessing;
- focal channel: `MT_253`;
- focal context begins at index `20000`.

**ETTh1**
- hourly ETT benchmark;
- focal series: `OT`;
- first 1024 observations used for the focal context;
- raw series values are used.

**Traffic**
- hourly, 48 month subset of the PEMS-SF dataset;
- multivariate road-occupancy benchmark;
- valid sensors ranked by variance;
- focal series: `sensor_406`;
- adversarial inputs are constrained to the valid occupancy range `[0, 1]`.

No external per-window z-score is used for the attack. The epsilon budget is applied directly in each dataset's model-input space.

---

## Threat Model

TS-Edit evaluates **white-box, gradient-based attacks** restricted to a selected temporal segment of the context.

Let:

- `x` be the clean context;
- `S` be the selected temporal subject;
- `y` be the held-out future;
- `f(x)` be the model forecast.

The attack maximizes:

```text
L_attack(x_adv) = MSE(f(x_adv), y)
```

subject to:

```text
||x_adv - x||_inf <= epsilon
```

with all positions outside `S` unchanged.

The primary attack radius is:

```text
epsilon = 0.2
```

This is an **absolute radius in model-input space**. It is not multiplied or divided by the standard deviation of the current window.

### Attack configuration

| Attack | Configuration |
|---|---|
| FGSM | one full-budget sign-gradient step |
| BIM | 10 projected sign-gradient steps |
| PGD | 50 steps, 5 random restarts |
| Tracing PGD | 20 steps, 2 random restarts |

PGD is stochastic because of its randomized initialization. FGSM and BIM are deterministic for a fixed model, context, subject, and attack configuration.

---

## Temporal Subject Selection

A continuous time series has no direct equivalent of the explicit subject token used in language-model editing.

TS-Edit therefore divides the 1024-step context into four contiguous candidate subjects:

```text
Q0:   0 - 255
Q1: 256 - 511
Q2: 512 - 767
Q3: 768 - 1023
```

Each quarter is attacked independently. The primary subject is the quarter whose masked attack produces the largest forecast MSE against the held-out future.

Tracing variants may additionally use gradient sensitivity to select a locally salient quarter. This variant-level selection is separate from the primary focal-window subject selection.

---

## Causal Tracing

TS-Edit adapts activation patching to TimesFM.

For a clean context and its adversarial counterpart:

1. run the clean input and cache internal activations;
2. run the adversarial input;
3. replace one adversarial activation at the subject patch positions with the corresponding clean activation;
4. continue the forward pass;
5. measure how much clean forecast behavior is restored.

The implementation traces:

- residual-stream sites;
- attention sites;
- MLP sites;

across all 20 transformer blocks.

The ROME layer is selected from the MLP sites using the strongest mean causal restoration across effective tracing variants. The strongest MLP layers form the multi-layer editing band used by MEMIT.

The localized sites are experimental results, not fixed architectural priors.

---

## Model Editing

### ROME

ROME performs a localized rank-one update to the selected feed-forward weight.

Subject-patch activations define the key direction. A target output change is optimized so that the adversarial context moves toward the pristine clean forecast. The optimized target is then converted into a rank-one weight update.

### Sequential ROME

Sequential ROME repeatedly recomputes and applies ROME updates at the same localized layer.

The experiments use:

```text
8 editing iterations
```

This makes it possible to study progressive restoration together with cumulative parameter drift and specificity.

### TimesFM-adapted MEMIT

The repository implements a **TimesFM-adapted MEMIT-style multi-layer editor**.

It distributes the desired representation correction across the strongest causal MLP layers and uses second-moment statistics estimated from real time-series preservation contexts.

The experiment's configuration uses:

```text
8 editing iterations
64 preservation contexts
regularization lambda = 15000
```

This adapts MEMIT's multi-layer editing principle to TimesFM's feed-forward representation space; it is not a byte-for-byte implementation of the original language-model MEMIT codebase.

All edited weights are restored after isolated experimental conditions so that one run does not contaminate the next.

---

## Evaluation

The experiments distinguish between:

- forecast error against the true future;
- deviation from the pristine clean forecast;
- recovery of attack-induced deviation;
- clean-input collateral drift.

Metrics include MSE, MAE, NRMSE, weighted quantile loss, causal restoration, full-horizon edit restoration, and specificity.

The main full-horizon restoration metric is:

```text
R_edit = 1 - ||y_edit - y_clean|| / ||y_adv - y_clean||
```

where:

- `y_clean` is the pristine clean forecast;
- `y_adv` is the attacked forecast;
- `y_edit` is the post-edit forecast.

Interpretation:

```text
R_edit = 1   complete recovery of the clean forecast
R_edit = 0   no improvement over the attacked forecast
R_edit < 0   the edit increased the attack-induced deviation
```

Specificity measures how much the edited model changes its prediction on the clean input. A strong repair should therefore combine **high restoration**, **low post-edit error**, and **low specificity error**.

Detailed numerical results are available in the executed notebooks and accompanying serialized result files.

---

## Core Experimental Configuration

| Parameter | Value |
|---|---:|
| Context length | 1024 |
| Forecast horizon | 128 |
| Primary epsilon | 0.2 |
| Epsilon sweep | 0.1, 0.2, 0.3, 0.4 |
| PGD steps / restarts | 50 / 5 |
| BIM steps | 10 |
| Tracing PGD steps / restarts | 20 / 2 |
| Tracing variants | 6 |
| Sequential ROME iterations | 8 |
| MEMIT iterations | 8 |
| MEMIT preservation contexts | 64 |
| MEMIT regularization lambda | 15000 |
| PGD seed sweep | 10 seeds |

---

## Reference Execution Environment

The reported experiments were executed on:

| Component | Specification |
|---|---|
| GPU | NVIDIA L4 |
| GPU memory | 23,034 MiB |
| GPU compute capability | 8.9 |
| CPU | Intel Xeon @ 2.20 GHz |
| CPU cores | 6 physical / 12 logical |
| PyTorch | 2.11.0+cu128 |
| PyTorch CUDA runtime | 12.8 |
| CUDA toolkit / NVCC | 12.8 (V12.8.93) |
| NVIDIA driver | 580.82.07 |

`nvidia-smi` reported CUDA 13.0 driver compatibility, while the PyTorch build and CUDA toolkit used by the runtime were CUDA 12.8.

A GPU is strongly recommended for the full pipeline, particularly for multi-restart PGD, causal tracing, iterative editing, and seed sweeps.

---

## Installation

The notebooks install TimesFM from the upstream repository:

```python
%pip install -q "timesfm[torch] @ git+https://github.com/google-research/timesfm.git" pyarrow
```

For a local environment:

```bash
python -m pip install "timesfm[torch] @ git+https://github.com/google-research/timesfm.git" pyarrow
python -m pip install numpy pandas matplotlib jupyter
```

A first uncached run also requires the TimesFM checkpoint and the corresponding public dataset.

> **Dependency note:** the current TimesFM installation command tracks the upstream Git repository rather than pinning a specific commit. A future archival release should pin the exact upstream revision for long-term reproduction.

---

## Running the Experiments

The notebooks are the primary experiment entry points.

### Electricity

```bash
cd electricity
jupyter notebook electricity.ipynb
```

### ETTh1

```bash
cd etth1
jupyter notebook etth1.ipynb
```

### Traffic

```bash
cd traffic
jupyter notebook traffic.ipynb
```

Execute the selected notebook from top to bottom.

The main workflow is:

```text
load TimesFM and dataset
        ↓
construct focal context
        ↓
select temporal subject
        ↓
generate adversarial input
        ↓
causal tracing and localization
        ↓
ROME / Sequential ROME / MEMIT
        ↓
restoration and specificity evaluation
        ↓
additional attack / epsilon / channel / seed analyses
```

The repository already includes executed outputs, so inspecting the reported experiments does not require rerunning the complete computational pipeline.

---

## Reproducibility Notes

### Seed sweep

The ten-seed experiment fixes the focal subject and localized editing sites before varying the PGD random seed. It therefore measures variability in the **attack-and-repair outcome under a common localization**, rather than relocalizing the model independently for every seed.

### Deterministic attacks

PGD is stochastic and is meaningfully summarized across random seeds.

FGSM and BIM are deterministic under a fixed configuration. Repeated identical FGSM/BIM evaluations should not be interpreted as independent stochastic replicates.

### GPU determinism

The code enables deterministic behavior where practical, but exact bitwise identity is not guaranteed across different PyTorch, CUDA, driver, and GPU configurations. Some attention-related GPU backward kernels can remain nondeterministic.

### Cache invalidation

Cached focal experiments should be regenerated if the attack definition, preprocessing, epsilon semantics, subject selection, causal tracing, localization rule, inference path, or editing implementation changes.

### Attack and repair objectives

The attacks maximize error against the **held-out future**.

The editors restore the attacked behavior toward the **pristine clean model forecast**.

This distinction is deliberate: the experiment studies repair of attack-induced model behavior rather than direct post-hoc fitting to the ground truth.

---

## Limitations

- The attacks, causal tracing, and editors require white-box access and gradients.
- The repair procedure uses a trusted clean reference and is not an autonomous deployment-time detector.
- The current implementation is architecture-aware and evaluated only on TimesFM 2.5-200M.
- Evaluation is limited to Electricity, ETTh1, and Traffic.
- A localized edit can still affect unrelated inputs, so specificity must be considered together with restoration.
- FGSM, BIM, and PGD are controlled robustness stress tests and do not represent every realistic sensor failure or physical attack.
- Full causal tracing and iterative editing are computationally expensive.

---

## Responsible Use

Time-series forecasts can inform decisions in power systems, transportation, finance, and other operational settings, where corrupted sensor inputs may lead to harmful downstream actions.

The white-box attacks in this repository are provided for controlled robustness evaluation and reproducibility and should be used only on systems and data for which the user is authorized to conduct adversarial testing.

Model editing is not a panacea for adversarial robustness. Deployment of TS-Edit or related methods would require application-specific validation, attack detection, monitoring, locality testing, and evaluation under realistic operational failure modes.

---

## Citation

Paper: [TS-Edit: A Model Editing Framework for Adversarial Defense in Time-Series Foundation Models](https://arxiv.org/abs/2612.04835)

### BibTeX

```bibtex
@article{achar2026tsedit,
  title         = {TS-Edit: A Model Editing Framework for Adversarial Defense in Time-Series Foundation Models},
  author        = {Achar, Vaibhav and Nagabhushan, Jathin Shettigar and
                   Bhardwaj, Abhishek and Sengupta, Saptarshi},
  year          = {2026},
  eprint        = {2612.04835},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi           = {10.48550/arXiv.2612.04835}
}
```

### APA

Achar, V., Nagabhushan, J. S., Bhardwaj, A., & Sengupta, S. (2026). TS-Edit: A model editing framework for adversarial defense in time-series foundation models. arXiv. https://doi.org/10.48550/arXiv.2612.04835
