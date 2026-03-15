# ORTHO-SAE

**Orthogonal Sparse Feature Decomposition for Vishing Detection**

*Sparse Autoencoders aren't just for interpreting text LLMs — here's a real-world audio safety application.*

![ORTHO-SAE Pipeline Overview](figures/Untitled-2026-01-17-2009.png)

---

## What Is This?

Voice phishing (vishing) cost victims over **$1.2 billion in 2023** alone. Scammers weaponize *manufactured urgency* — "your account is compromised, act NOW" — to hijack decision-making. The hard part? Real emergencies sound urgent too. A 911 caller reporting a fire is genuinely desperate. You need to separate **authentic urgency** from **manipulative urgency**, and surface-level acoustics aren't enough.

ORTHO-SAE demonstrates how **Sparse Autoencoders (SAEs)** — a technique from mechanistic interpretability — can be applied beyond interpretability demos to build a real, deployable safety system. We decompose the internal audio representations of a multimodal LLM into sparse, interpretable features that distinguish genuine emergencies from scripted manipulation.

### Key Results

| Metric | Value |
|---|---|
| 3-way classification accuracy (normal / authentic / manipulative) | **99.3%** |
| Binary vishing detection accuracy | **99.4%** |
| Binary AUC-ROC | **0.9999** |
| Sparse urgency gate precision (50 features) | **100%** (zero false positives) |

## How It Works

We run audio through **Qwen3-Omni** (a multimodal LLM with a 64-layer MoE Thinker) and extract hidden-state activations at four target layers. BatchTopK SAEs decompose these 2,048-d dense vectors into **16,384 sparse, interpretable features** — each corresponding to a specific acoustic or semantic pattern the model has learned.

![Qwen3-Omni Architecture with Target Extraction Layers](figures/qwen3_omni_architecture.png)

The pipeline has four stages:

1. **Dataset Construction** — 34,591 audio segments from FTC robocall recordings, real 911 calls, LibriSpeech, and RAVDESS across 3 urgency categories
2. **Activation Extraction** — Forward pass through Qwen3-Omni, capturing Thinker hidden states at layers 8, 18, 32, and 44
3. **SAE Training** — BatchTopK SAEs (d_sae=16,384, k=50 active features) trained per layer with AuxK dead-feature prevention
4. **Classification & Analysis** — Downstream urgency classifiers on SAE features, plus interpretability analysis

![ORTHO-SAE Pipeline](figures/ortho_sae_pipeline.png)

### Why Layer 32?

Layer 32 (of 64) consistently dominates across all evaluation settings. Early layers (8) still process raw acoustics. Late layers (44) have begun specializing for generation. Layer 32 sits at the **semantic sweet spot** — where the model has fully integrated acoustic features with linguistic and pragmatic understanding to form rich representations of speaker intent.

### The Sparse Urgency Gate

The most practically significant finding: a classifier using only **50 SAE features** achieves **100% precision** on vishing detection — zero false positives. This enables a two-stage cascaded deployment:

- **Stage 1 — Sparse Gate** (50 features): Processes every call in <1ms. If triggered, flag as vishing with absolute confidence.
- **Stage 2 — Full Classifier** (16,384 features): Catches the remaining cases with 99.78% recall.

## Why SAEs? (Beyond Interpretability Demos)

Most SAE research has focused on finding features like "the Golden Gate Bridge" inside text models. This project shows SAEs are a **general-purpose tool** for decomposing neural representations with real-world impact:

- **Interpretable safety classifiers** — Unlike black-box models, SAE features can explain *why* a call was flagged ("features 13201 and 6609 activated strongly" can be traced to specific manipulation patterns)
- **Ultra-sparse deployment** — The 50-feature gate is a single dot product, runnable on any telephony infrastructure
- **Cross-domain transfer** — The same pipeline could detect coercion in hotline calls, manipulation in telemarketing, or deceptive intent in recorded speech
- **SAE > PCA** — SAE features consistently outperform PCA baselines, and the 100%-precision sparse gate is only possible with SAE features (PCA components are dense and uninterpretable)

## Repository Structure

```
ORTHO-SAE/
├── notebooks/                   # Jupyter notebooks (interactive walkthrough)
│   ├── 01_build_dataset.ipynb
│   ├── 02_extract_activations.ipynb
│   ├── 03_train_sae.ipynb
│   ├── 04_analyze_features.ipynb
│   ├── 05_classification.ipynb
│   └── 06_visualization.ipynb
│
├── src/ortho_sae/               # Core library (installable package)
│   ├── sae/
│   │   ├── model.py             # BatchTopK SAE (Gao et al. 2024) with AuxK loss
│   │   ├── trainer.py           # Training loop, W&B logging, decoder norm constraints
│   │   └── analysis.py          # SAE-level analysis utilities
│   ├── extraction/
│   │   ├── activation_extractor.py  # Qwen3-Omni forward pass & hidden state capture
│   │   └── activation_store.py      # Efficient activation tensor storage
│   ├── data/
│   │   ├── dataset_builder.py   # Multi-source dataset curation & splitting
│   │   └── audio_processor.py   # Resampling, segmentation, normalization
│   ├── analysis/
│   │   ├── classifier.py        # Urgency classifiers (full, top-K, PCA baseline)
│   │   ├── metrics.py           # Evaluation metrics & confusion matrices
│   │   └── dashboard.py         # Streamlit interactive dashboard
│   ├── utils/
│   │   ├── reproducibility.py   # Seed management & deterministic settings
│   │   ├── logging.py           # Structured logging setup
│   │   └── io.py                # I/O utilities
│   └── config.py                # Pydantic-validated YAML config system
│
├── scripts/                     # CLI pipeline steps (same logic as notebooks)
│   ├── 01_build_dataset.py      # Curate audio from FTC, 911, LibriSpeech, RAVDESS
│   ├── 02_extract_activations.py # Extract Thinker hidden states at 4 target layers
│   ├── 03_train_sae.py          # Train BatchTopK SAEs per layer
│   ├── 04_analyze_features.py   # Feature interpretability & UMAP visualization
│   ├── 05_train_classifier.py   # Train & evaluate urgency classifiers
│   └── 06_dashboard.py          # Launch Streamlit exploration dashboard
│
├── configs/                     # YAML configuration files
│   ├── data/dataset_config.yaml
│   ├── extraction/qwen3_omni_extract.yaml
│   └── sae/sae_train.yaml
│
├── figures/                     # Architecture diagrams & pipeline overview
├── RESEARCH_PAPER.md            # Full write-up: background, method, results, analysis
├── Makefile                     # Run pipeline steps (make all, make train, etc.)
└── pyproject.toml               # Package config & dependencies
```

## Notebooks

The `notebooks/` directory contains six Jupyter notebooks that walk through the entire experiment step by step. Each notebook is self-contained with inline visualizations, audio playback, and commentary. They are the recommended way to understand and reproduce the research.

You can run them in two ways:
- **Sequentially**: Run 01 through 06 in order to reproduce the full experiment from scratch
- **From pre-computed outputs**: Notebooks 04-06 can run independently if you already have trained SAEs and cached activations (e.g., from the `scripts/` pipeline or a shared data dump)

### 01 — Build Dataset ([`01_build_dataset.ipynb`](notebooks/01_build_dataset.ipynb))

Downloads, processes, and labels audio from four sources into a unified HuggingFace `DatasetDict`.

**What it does:**
- Downloads FTC robocall recordings (vishing), 911 emergency calls, LibriSpeech (neutral speech), and RAVDESS (emotional speech)
- Resamples all audio to 16kHz mono
- Segments long recordings into 10-15s clips (minimum 3s)
- Assigns labels: `urgent_manipulative`, `urgent_authentic`, `normal`
- Creates stratified 70/15/15 train/val/test splits
- Visualizes class distribution per split
- Provides audio playback for spot-checking each category

**Output:** `data/processed/hf_dataset/` — a HuggingFace DatasetDict with 34,591 audio segments

**Config:** `configs/data/dataset_config.yaml` — controls source paths, segment duration, sample rate, and split ratios

### 02 — Extract Activations ([`02_extract_activations.ipynb`](notebooks/02_extract_activations.ipynb))

Loads Qwen3-Omni and extracts Thinker hidden states at four target layers for every audio sample.

**What it does:**
- Loads `Qwen3-Omni-30B-A3B` (AWQ 4-bit quantized, ~28 GB on GPU)
- Runs each audio sample through the model and captures hidden states h ∈ R^2048 at layers 8, 18, 32, and 44
- Stores per-token activations as tensors (shape `[seq_len, 2048]` per sample per layer)
- Includes a hardware check cell (designed for NVIDIA DGX Spark / GB10)
- Supports **resumable extraction** — if interrupted, set `RESUME_FROM` to the last completed sample index and re-run

**Output:** `activations/` — one tensor file per sample per layer

**Config:** `configs/extraction/qwen3_omni_extract.yaml` — model name, dtype, target layers

**Runtime:** ~8-16 hours for ~24K samples at batch size 1. This is the expensive step. All subsequent notebooks are lightweight.

### 03 — Train SAEs ([`03_train_sae.ipynb`](notebooks/03_train_sae.ipynb))

Trains one BatchTopK Sparse Autoencoder per target layer on the cached activations.

**What it does:**
- Loads cached activation tensors from notebook 02
- Trains a BatchTopK SAE per layer with: d_in=2048, d_sae=16,384, k=50, AuxK dead-feature loss
- Enforces unit-norm decoder columns after each gradient step
- Logs training metrics (reconstruction loss, L0 sparsity, dead feature %) to W&B (optional)
- Post-training inspection: verifies L0=50, checks for dead features
- Visualizes feature activation frequency distribution and L0 distribution per layer

**Output:** `outputs/models/layer_XX/final.pt` — trained SAE state dicts

**Config:** `configs/sae/sae_train.yaml` — architecture (d_sae, k), training (lr, steps, batch size), AuxK coefficient

**Runtime:** ~15-30 minutes per layer on GPU, ~1-2 hours on CPU. Memory requirement is light (<2 GB) — the Qwen3-Omni model should be unloaded before running this.

### 04 — Analyze Features ([`04_analyze_features.ipynb`](notebooks/04_analyze_features.ipynb))

The core interpretability notebook. Analyzes what each SAE feature has learned and which features discriminate between urgency categories.

**What it does:**
- Computes **category activation profiles** — mean activation of each of the 16,384 features, broken down by `normal`, `urgent_authentic`, and `urgent_manipulative`
- Identifies four types of **discriminative features**:
  - *Manipulation-specific* — fire strongly on vishing but not authentic emergencies (e.g., Feature 13201 at layer 32, the top manipulation detector)
  - *Authenticity-specific* — fire on real emergencies but not vishing (e.g., irregular breathing, voice breaking)
  - *Urgency-general* — fire on both urgent categories but not normal speech (shared prosodic signatures)
  - *Most variable* — highest variance features, useful for anomaly detection
- Finds **max-activating examples** for each top feature — which audio clips cause the strongest response
- Computes **UMAP projections** of the 16,384-d SAE feature space down to 2D for visualization
- Generates **category activation heatmaps** showing how the top 100 features differ across classes
- Performs a **cross-layer separation analysis** comparing inter-class vs intra-class distances

**Output:** `outputs/features/layer_XX/` — profiles, discriminative feature lists, max-activating indices, UMAP embeddings, per-sample activations

### 05 — Classification ([`05_classification.ipynb`](notebooks/05_classification.ipynb))

Trains and evaluates downstream classifiers on SAE features, plus baselines and the sparse urgency gate.

**What it does:**
- **3-way classification** (normal / authentic / manipulative) with three approaches per layer:
  - All 16,384 SAE features → Logistic Regression
  - Top-50 discriminative features → L1-regularized Logistic Regression
  - PCA baseline (top-50 principal components of raw activations)
- **Cross-layer comparison** — bar charts of Macro F1 across layers and methods
- **Confusion matrices** for the best layer (layer 32)
- **Per-class performance breakdown** — precision, recall, F1 for each urgency category
- **Binary vishing detection** — collapses to `urgent_manipulative` vs everything else
- **Sparse feature gate sweep** — tests K = {5, 10, 20, 50, 100} manipulation-specific features as a lightweight vishing detector. Key finding: **100% precision at all K values**, with recall scaling from 49.7% (K=5) to 64.1% (K=50)
- **ROC curves** and AUC-ROC computation
- Full results summary table with all layers, methods, and metrics

**Output:** `outputs/features/layer_XX/classification.json`, `binary_vishing.json`, `gate_sweep.json`

### 06 — Visualization & Dashboard ([`06_visualization.ipynb`](notebooks/06_visualization.ipynb))

Interactive exploration notebook with Plotly visualizations and audio playback. Best used after notebooks 04-05 have generated results.

**What it does:**
- **Interactive UMAP** — Plotly scatter plot where you can hover over points to see sample index and label, zoom into clusters, and explore the feature space
- **Feature browser with audio playback** — select a discriminative feature category (e.g., `manipulation_specific`), pick a feature rank, and listen to its top-activating audio samples directly in the notebook. Hear what "Feature 13201" actually sounds like.
- **Temporal feature activation** — plots how SAE features activate across time *within a single audio clip*. Reveals whether manipulation features fire at specific moments (e.g., "act now" pressure points) or sustain throughout the call. Includes side-by-side comparison of a vishing sample vs an authentic emergency sample on the same features.
- **Full results summary** — prints classification metrics for all layers and methods

**Also available as a Streamlit app:**
```bash
streamlit run src/ortho_sae/analysis/dashboard.py
```

### Notebook Tips

- All notebooks auto-install the `ortho_sae` package from the project root (`%pip install -e /path/to/ORTHO_SAE`)
- All notebooks use `seed_everything(42)` for reproducibility
- YAML configs in `configs/` control all hyperparameters — you can modify them without editing notebook code
- Notebook 02 requires a GPU with ~28 GB for the quantized model. All other notebooks run fine on CPU
- If you only want to explore the results without re-running the full pipeline, start from notebook 04 with pre-computed activation files

## Quick Start

### Installation

```bash
# Clone the repo
git clone https://github.com/<your-username>/ORTHO-SAE.git
cd ORTHO-SAE

# Create environment and install
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### Run the Full Pipeline

```bash
make all    # Runs: dataset → extract → train → analyze → classify
```

Or run individual steps:

```bash
make dataset    # 01: Build dataset from audio sources
make extract    # 02: Extract activations from Qwen3-Omni
make train      # 03: Train SAEs
make analyze    # 04: Analyze features
make classify   # 05: Train classifiers
make dashboard  # 06: Launch Streamlit dashboard
```

### Requirements

- Python >= 3.10
- PyTorch >= 2.1
- GPU with sufficient VRAM for Qwen3-Omni inference (4-bit quantized: ~12GB)
- See `pyproject.toml` for full dependency list

## Dataset

| Category | Source | Samples | Description |
|---|---|---|---|
| **Manipulative** | FTC Robocall Dataset | 2,900 | Real vishing/scam recordings (IRS, tech support, bank fraud) |
| **Authentic Emergency** | 911 Recordings + RAVDESS | 24,143 | Real emergency calls + acted emotional speech |
| **Normal** | LibriSpeech + RAVDESS | 2,359 | Read speech + neutral emotional speech |

All audio is resampled to 16kHz mono, segmented into 12s clips (minimum 3s), with 70/15/15 train/val/test split.

## Technical Details

### SAE Architecture

- **Input**: Hidden states h ∈ R^2048 from Qwen3-Omni Thinker
- **Encoder**: W_enc (16384 x 2048) + b_enc → ReLU → BatchTopK (k=50)
- **Decoder**: W_dec (2048 x 16384) + b_dec, unit-norm column constraint
- **Loss**: MSE reconstruction + AuxK auxiliary loss for dead feature prevention
- **Training**: 100 epochs per layer, Adam optimizer

### Classification Approaches

| Approach | Description |
|---|---|
| All Features | Logistic regression on full 16,384 SAE features |
| Top-K Sparse | L1-regularized logistic regression → sparse feature selection |
| PCA Baseline | Logistic regression on top-50 principal components |

## Stack

PyTorch | HuggingFace Transformers | scikit-learn | Streamlit | Weights & Biases | Pydantic | librosa | UMAP

## Citation

If you use this work, please cite:

```bibtex
@misc{orthosae2026,
  title={Sparse Autoencoder-Based Detection of Urgency Manipulation in Voice Communications},
  author={ORTHO-SAE Contributors},
  year={2026},
  url={https://github.com/<your-username>/ORTHO-SAE}
}
```

## References

- Gao, L., et al. (2024). [Scaling and Evaluating Sparse Autoencoders](https://arxiv.org/abs/2406.04093). arXiv:2406.04093
- Bricken, T., et al. (2023). [Towards Monosemanticity](https://transformer-circuits.pub/2023/monosemantic-features). Anthropic Research
- Templeton, A., et al. (2024). [Scaling Monosemanticity](https://transformer-circuits.pub/2024/scaling-monosemanticity). Anthropic Research
- Qwen Team. (2025). Qwen3-Omni Technical Report. Alibaba Research

## License

MIT
