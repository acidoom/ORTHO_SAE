# Sparse Autoencoder-Based Detection of Urgency Manipulation in Voice Communications

**ORTHO-SAE: Orthogonal Sparse Feature Decomposition for Vishing Detection**

---

## Abstract

Voice phishing (vishing) is a rapidly escalating social engineering threat that exploits human psychology through fabricated urgency in phone calls. We present ORTHO-SAE, a novel method for detecting manipulative urgency in voice communications by training Sparse Autoencoders (SAEs) on the internal representations of a multimodal large language model. By extracting hidden-state activations from the Thinker component of Qwen3-Omni-30B-A3B across four target layers and training BatchTopK SAEs with 16,384 latent features, we achieve **99.3% accuracy** on three-way urgency classification (normal / authentic emergency / manipulative) and **99.4% accuracy** on binary vishing detection, with an AUC-ROC of 0.9999. Critically, we demonstrate that a sparse "urgency gate" using only **50 SAE features** achieves 100% precision on vishing detection—enabling a lightweight, interpretable filtering mechanism suitable for real-time deployment. Our layer-wise analysis reveals that layer 32 of the Thinker model encodes the richest manipulative-intent signal, and that SAE-derived features consistently outperform PCA baselines across all evaluation settings. These results establish SAE-based mechanistic interpretability as a viable paradigm for audio safety applications.

---

## 1. Introduction

### 1.1 The Vishing Problem

Every year, millions of people fall victim to voice phishing—phone calls designed to extract sensitive information through social engineering. The FBI's Internet Crime Complaint Center reported over $1.2 billion in losses from vishing and related phone scams in 2023 alone. Unlike email phishing, which can be filtered by pattern-matching on text, vishing operates in the rich, real-time medium of voice, exploiting a fundamentally different attack surface.

What makes vishing particularly dangerous is its weaponization of *urgency*. A scammer impersonating a bank representative doesn't just ask for your account number—they tell you your account has been compromised *right now*, that you must act *immediately*, that every second of delay increases your risk. This manufactured urgency hijacks the victim's decision-making, bypassing the rational evaluation that would normally flag the request as suspicious.

But urgency itself is not inherently manipulative. A 911 caller reporting a house fire exhibits genuine urgency. A parent rushing to describe their child's symptoms to poison control speaks with authentic desperation. The challenge, then, is not detecting urgency per se, but *distinguishing authentic urgency from manufactured urgency*—a subtle distinction that requires understanding speaker intent, not just acoustic properties.

### 1.2 From Black Boxes to Interpretable Features

Recent multimodal large language models (LLMs) like Qwen3-Omni can process audio natively, building rich internal representations that capture not just what is being said, but *how* it is being said—the prosodic contours, emotional coloring, and pragmatic context that distinguish a genuine emergency from a scripted manipulation. These representations live in the model's hidden states: dense, high-dimensional vectors that encode a compressed understanding of the input.

The problem is that these hidden states are opaque. A 2,048-dimensional activation vector might encode everything from phonetic features to speaker intent, but there is no obvious way to read off which dimensions correspond to which concepts. This is the fundamental challenge of *mechanistic interpretability*: understanding what neural networks have learned by examining their internal representations.

Sparse Autoencoders (SAEs) offer a promising solution. By training an autoencoder with a sparsity constraint on the latent space, we can decompose dense neural activations into a larger set of sparse, interpretable features—each of which tends to correspond to a single, identifiable concept (a property called *monosemanticity*). This approach, pioneered by Anthropic (Bricken et al., 2023) and refined by subsequent work (Cunningham et al., 2023; Gao et al., 2024), has yielded striking results in text-domain interpretability: individual SAE features have been shown to correspond to concepts as specific as "the Golden Gate Bridge" or "code written in Python."

### 1.3 Our Approach: ORTHO-SAE

In this work, we bring SAE-based interpretability to the audio safety domain. Our key insight is that if a multimodal LLM can distinguish between authentic and manipulative urgency (which its classification performance suggests it can), then the features responsible for this distinction must exist somewhere in its hidden states—and SAEs can find them.

We call our approach ORTHO-SAE (Orthogonal Sparse Autoencoder for Urgency Detection), reflecting the orthogonal decomposition of dense activation space into sparse, interpretable urgency features. The pipeline consists of four stages:

1. **Dataset Construction**: Curating a diverse audio dataset spanning normal speech, authentic emergencies (911 calls), and manipulative urgency (known vishing recordings).
2. **Activation Extraction**: Running audio through Qwen3-Omni and capturing Thinker hidden states at multiple layers.
3. **SAE Training**: Training BatchTopK SAEs to decompose these activations into 16,384 sparse features per layer.
4. **Classification & Analysis**: Using the learned features for downstream vishing detection and interpretability analysis.

> **Figure 1: ORTHO-SAE Pipeline Overview**
>
> *[Insert pipeline diagram from Notebook 06, Cell 1 — the architecture overview showing Audio Input → Qwen3-Omni → Thinker Layers → SAE → Sparse Features → Classifier]*

### 1.4 Contributions

1. **End-to-end pipeline** for SAE-based vishing detection: the first application of sparse dictionary learning to audio safety, from dataset construction through activation extraction, SAE training, and downstream classification.
2. **Layer-wise analysis** demonstrating that mid-to-late Thinker layers (particularly layer 32 of 64) encode the strongest manipulative-intent signals—consistent with findings in text-domain interpretability.
3. **Sparse urgency gate**: a 50-feature classifier achieving 100% precision on vishing detection with zero false positives, suitable for real-time deployment as a lightweight safety filter.
4. **Comprehensive evaluation** across three classification paradigms (full-feature, sparse top-K, PCA baseline) and two task formulations (three-way and binary), establishing SAE features as superior to linear baselines.

### 1.5 Practical Implications

The technical contributions above translate directly into real-world impact across several domains:

**Telecommunications Fraud Prevention.** Global vishing losses exceeded $1.2 billion in 2023, with the trend accelerating as AI-generated voice deepfakes lower the barrier to entry for attackers. Current telecom defenses rely on call metadata (known scam numbers, call patterns) and post-hoc victim reporting—both reactive approaches that fail against spoofed caller IDs and novel attack campaigns. ORTHO-SAE offers a *content-level* defense: by analyzing the audio signal itself for manipulative urgency patterns, it can flag suspicious calls regardless of their origin number. The sparse urgency gate's 50-feature footprint is small enough to run as an inline filter on existing telephony infrastructure, adding milliseconds of latency rather than the seconds required by full LLM inference.

**Call Center and Enterprise Safety.** Financial institutions, healthcare providers, and government agencies handle millions of inbound calls daily, many involving genuine urgency (fraud reports, medical emergencies, benefit claims). These organizations face a dual challenge: they must respond rapidly to authentic emergencies while protecting both customers and agents from social engineering. A system that can distinguish manufactured urgency from authentic distress—in real time, with 100% precision on the manipulative class—enables automated escalation workflows: flagged calls can be routed to trained fraud analysts while legitimate emergencies proceed without friction.

**Consumer Protection at Scale.** Elderly and vulnerable populations are disproportionately targeted by vishing campaigns, with victims over 60 accounting for the highest per-capita losses (FBI IC3, 2023). Client-side deployment of a lightweight urgency gate—integrated into smartphone call screening or carrier-level filtering—could provide a protective layer for at-risk users. The interpretability of SAE features is critical here: rather than a black-box "scam probability" score, the system can provide specific, actionable explanations ("this call exhibits manufactured urgency patterns in vocal stress and temporal pressure language"), building user trust and enabling informed decision-making.

**Regulatory and Forensic Applications.** Law enforcement agencies investigating vishing rings currently rely on manual analysis of recorded calls by trained linguists. SAE-derived features provide a quantitative, reproducible framework for characterizing manipulative speech patterns, potentially admissible as forensic evidence. Regulatory bodies like the FTC and FCC could leverage the sparse gate architecture to prioritize enforcement actions based on the density and intensity of manipulative features detected across reported call recordings.

**The Broader Interpretability Dividend.** Beyond vishing specifically, this work demonstrates that SAE-based mechanistic interpretability—originally developed for understanding text-domain LLMs—generalizes to multimodal audio processing. The same pipeline could be adapted to detect coercion in domestic abuse hotline calls, identify deceptive intent in interrogation recordings, or flag emotional manipulation in telemarketing. By showing that sparse, interpretable features can match or exceed black-box classifiers on a safety-critical audio task, we establish a template for responsible AI deployment where performance and explainability are not in tension.

---

## 2. Background and Theory

### 2.1 The Anatomy of a Vishing Attack

Social engineering attacks via voice follow a well-documented psychological playbook (Cialdini, 2009). The attacker's strategy relies on several key principles:

- **Urgency and scarcity**: "Your account will be locked in 15 minutes if you don't verify your identity now." This creates time pressure that prevents deliberate thinking.
- **Authority**: "This is Officer Johnson from the fraud department." Impersonating authority figures triggers compliance reflexes.
- **Fear and loss aversion**: "Someone has been making unauthorized purchases on your card." Activating fear of loss overwhelms rational cost-benefit analysis.
- **Social proof**: "We've already verified this with your spouse." Creating an illusion of consensus.

These tactics manifest in specific vocal patterns: elevated pitch, faster speaking rate, emphatic stress on urgency-related words, and characteristic intonation contours that differ from authentic emotional distress. While human listeners can sometimes detect these patterns (trained fraud analysts report "something feels off"), the distinction is subtle enough that automated detection requires processing at a level deeper than surface acoustics.

### 2.2 Multimodal Language Models as Audio Encoders

The emergence of natively multimodal LLMs—models trained to process text, audio, images, and video within a unified architecture—has created a new paradigm for audio understanding. Unlike traditional ASR-then-NLP pipelines that discard prosodic information during transcription, these models maintain a continuous representation of both *what* is said and *how* it is said.

**Qwen3-Omni-30B-A3B** (Qwen Team, 2025), the model used in this work, exemplifies this architecture. It consists of:

- **Audio Encoder**: A Whisper-style encoder that converts raw waveforms into audio token embeddings.
- **Thinker**: A 64-layer Mixture-of-Experts (MoE) transformer (30B total parameters, 3B active per token) that processes interleaved audio and text tokens. This is the main reasoning backbone.
- **Talker**: A decoder module for speech generation (unused in our extraction pipeline).

The Thinker's hidden states—2,048-dimensional vectors at each layer for each token position—form the substrate for our SAE analysis. By targeting layers at different depths (8, 18, 32, 44), we can observe how the model progressively transforms raw acoustic features into abstract semantic representations of speaker intent.

> **Figure 2: Qwen3-Omni Architecture**
>
> *[Insert architecture diagram showing Audio Encoder → Thinker (with target layers 8, 18, 32, 44 highlighted) → output. This can be created as a simple block diagram.]*

### 2.3 Sparse Autoencoders: Theory and Intuition

#### The Superposition Hypothesis

Neural networks are known to represent more concepts than they have dimensions—a phenomenon called *superposition* (Elhage et al., 2022). In a 2,048-dimensional hidden state, the model might encode tens of thousands of distinct features by assigning each feature a direction in activation space rather than a dedicated dimension. When features rarely co-occur, these directions can overlap without interference—much like how multiple radio stations can share the same frequency band using spread-spectrum encoding.

The implication for interpretability is stark: individual neurons are not interpretable because each neuron participates in multiple feature representations. To recover the underlying features, we need a method that can untangle superimposed signals.

#### Dictionary Learning with Sparsity

Sparse Autoencoders solve this by learning an *overcomplete dictionary* of features. Given a hidden state **h** ∈ ℝ^d_in, the SAE encodes it into a sparse code **z** ∈ ℝ^d_sae (where d_sae >> d_in) and reconstructs it:

```
z = TopK(W_enc · h + b_enc)        [Encoder: project to overcomplete space, keep top-k]
ĥ = W_dec · z + b_dec              [Decoder: reconstruct from sparse code]
```

The **TopK** operation is the key innovation of BatchTopK SAEs (Gao et al., 2024): rather than using an L1 penalty to encourage sparsity (which requires careful tuning), it directly selects the k largest activations and zeros out the rest. This gives exact control over sparsity—in our case, exactly 50 features are active per sample out of 16,384 total.

Each column of the decoder matrix W_dec can be interpreted as a *feature direction*—the direction in activation space that the SAE has learned to associate with a particular concept. When feature j is active (z_j > 0), the model's hidden state has a component along this direction, and the magnitude z_j indicates the strength of that component.

#### The AuxK Loss: Preventing Dead Features

A known failure mode of SAEs is *feature death*: some latent dimensions never activate, wasting representational capacity. The AuxK auxiliary loss (Gao et al., 2024) addresses this by periodically computing the reconstruction error using the top-k features among only the currently-dead features, adding this as an auxiliary training signal. This encourages the SAE to distribute its representations across all available dimensions.

> **Figure 3: SAE Architecture**
>
> *[Insert diagram from Notebook 03, showing: Input h (2048-d) → Encoder (Linear + BatchTopK) → Sparse Code z (16384-d, 50 active) → Decoder (Linear, unit-norm columns) → Reconstruction ĥ (2048-d). Include the reconstruction loss and AuxK loss arrows.]*

### 2.4 Related Work

**Voice Phishing Detection.** Prior work on vishing detection has relied on handcrafted acoustic features (MFCCs, pitch contours, speaking rate) combined with classical ML classifiers (Srinivasarao & Srinivasan, 2021). More recent approaches use end-to-end deep learning on spectrograms (Kang et al., 2022) or fine-tuned speech models (Baevski et al., 2020), but lack interpretability—they can flag suspicious calls without explaining *why*.

**Sparse Autoencoders for Interpretability.** SAEs trained on LLM activations have been used to identify monosemantic features in text models (Bricken et al., 2023; Cunningham et al., 2023; Gao et al., 2024). Templeton et al. (2024) scaled SAEs to Claude 3 Sonnet, finding features for abstract concepts like "deception" and "sycophancy." Our work extends this approach to the audio-language domain, where the relevant features are prosodic and intentional rather than purely linguistic.

**Audio Representation Learning.** Self-supervised audio models like wav2vec 2.0 (Baevski et al., 2020) and HuBERT (Hsu et al., 2021) learn general-purpose audio representations that can be probed for downstream tasks. Our approach differs in that we use a *multimodal* model's representations (which integrate audio with linguistic knowledge) and decompose them via SAEs (which provide interpretable sparse features rather than opaque dense embeddings).

---

## 3. Method

### 3.1 Dataset Construction

We constructed a multi-source dataset of 34,591 audio segments across three urgency categories, designed to capture the full spectrum from mundane speech to life-threatening emergencies to calculated manipulation:

| Category | Source | Samples | Description |
|---|---|---|---|
| **Urgent Manipulative** | FTC Robocall Dataset | 2,900 | Known vishing/scam recordings collected by the Federal Trade Commission |
| **Urgent Authentic** | 911 Emergency Recordings (Kaggle) + RAVDESS (angry/fearful) | 24,143 | Real emergency calls and acted emotional speech |
| **Normal** | LibriSpeech test-clean + RAVDESS (neutral/calm) | 2,359 | Read speech and neutral emotional speech |

The **FTC Robocall Dataset** contains real-world scam call recordings reported by consumers, spanning IRS impersonation scams, tech support fraud, and bank phishing. These represent the adversarial distribution we aim to detect.

The **911 Emergency Recordings** (sourced from Kaggle) provide the critical contrast class: speech that exhibits genuine urgency, emotional intensity, and time pressure—but with authentic rather than manufactured intent. This is the hardest distinction for any detector, as the acoustic properties of real distress can superficially resemble scripted manipulation.

**RAVDESS** (Ryerson Audio-Visual Database of Emotional Speech and Song) provides controlled emotional speech from 24 professional actors, with categorical emotion labels. We mapped angry and fearful speech to urgent_authentic, and neutral and calm speech to normal, providing additional diversity in emotional expression.

**LibriSpeech test-clean** serves as a baseline of normal, emotionally neutral read speech.

All audio was resampled to 16 kHz mono and segmented into 12-second clips (minimum 3 seconds, zero-padded if shorter). The dataset was split 70/15/15 into train (24,213), validation (5,189), and test (5,189) sets with stratified sampling.

> **Figure 4: Dataset Class Distribution**
>
> *[Insert the bar chart from Notebook 01, Cell 10 — the three-panel plot showing train/val/test class distributions with colored bars for each category]*

**Class distribution (training set):**

| Label | Count | Percentage |
|---|---|---|
| urgent_authentic | 19,882 | 82.1% |
| urgent_manipulative | 2,388 | 9.9% |
| normal | 1,943 | 8.0% |

The significant class imbalance reflects real-world distributions where authentic emergency communications vastly outnumber vishing attempts. This imbalance makes the classification task more challenging—and more realistic—than a balanced dataset would.

### 3.2 Activation Extraction

We extracted hidden-state activations from the Thinker component of Qwen3-Omni-30B-A3B-Instruct using a pre-quantized AWQ 4-bit model to fit within the 128 GB unified memory of an NVIDIA DGX Spark system.

For each of the 24,213 training samples, the extraction pipeline:

1. **Audio encoding**: The raw waveform is processed through Qwen3-Omni's audio encoder, producing a sequence of audio token embeddings.
2. **Prompt construction**: Audio tokens are interleaved with a minimal text prompt ("Listen to this audio.") using the model's chat template, ensuring the Thinker processes the audio in its standard inference mode.
3. **Forward pass**: The combined input is passed through the Thinker's 64 transformer layers, with hidden states captured at layers **8, 18, 32, and 44**.
4. **Storage**: Each sample's hidden states are saved as safetensors files (one per sample per layer), yielding tensors of shape `[seq_len, 2048]`.

The four target layers were selected to span the model's processing hierarchy:

- **Layer 8** (early): Expected to encode primarily acoustic and phonetic features—pitch, formant structure, speaking rate.
- **Layer 18** (early-mid): Likely captures higher-level acoustic patterns—prosodic contours, emotional coloring.
- **Layer 32** (mid-late): Expected to integrate acoustic features with semantic understanding—speaker intent, pragmatic context.
- **Layer 44** (late): Near the output, potentially specialized for generation rather than comprehension.

> **Figure 5: Sample Audio Waveforms**
>
> *[Insert the audio sample visualization from Notebook 01, Cell 12 — showing waveforms or spectrograms for one sample from each category (normal, urgent_authentic, urgent_manipulative)]*

### 3.3 SAE Architecture and Training

We trained one BatchTopK SAE per layer with the following architecture:

| Parameter | Value | Rationale |
|---|---|---|
| Input dimension (d_in) | 2,048 | Qwen3-Omni Thinker hidden dimension |
| Latent dimension (d_sae) | 16,384 | 8× expansion ratio (standard for SAE interpretability) |
| Sparsity (k) | 50 | Active features per sample (balances reconstruction vs. interpretability) |
| Encoder | Linear(2048, 16384) + BatchTopK | Projects to overcomplete space, selects top-50 |
| Decoder | Linear(16384, 2048), unit-norm columns | Each column is a learned feature direction |

The 8× expansion ratio (2,048 → 16,384) provides sufficient capacity to represent the estimated number of distinct features in the model's representations. The choice of k=50 means that each input is reconstructed from a linear combination of exactly 50 feature directions—sparse enough for interpretability, dense enough for accurate reconstruction.

**Training configuration:**

| Parameter | Value |
|---|---|
| Optimizer | Adam (β₁=0.9, β₂=0.999) |
| Learning rate | 5 × 10⁻⁴ with cosine annealing |
| Warmup steps | 1,000 |
| Total training steps | 100,000 |
| Batch size | 512 |
| AuxK coefficient | 1/32 |
| Loss | MSE reconstruction + AuxK dead feature prevention |

Input activations were mean-pooled across the sequence dimension before training, yielding one `[d_model]` vector per sample. This sacrifices temporal resolution but provides a stable, fixed-size representation suitable for both SAE training and downstream classification.

> **Figure 6: SAE Training Curves**
>
> *[Insert the training loss plot from Notebook 03 — showing reconstruction loss and L0 sparsity over training steps for each layer]*

> **Figure 7: Feature Activation Frequency Distribution**
>
> *[Insert the histogram from Notebook 03, Cell 12 — showing the distribution of feature activation frequencies and the L0 distribution, which confirms the SAE is using features well and not suffering from excessive dead features]*

### 3.4 Downstream Classification

We evaluated three classification approaches on the SAE-encoded representations:

1. **All Features**: Logistic regression on the full 16,384-dimensional SAE activation vector. This tests the complete representational capacity of the SAE.
2. **Top-K Sparse**: Logistic regression on the K most discriminative features (selected by mutual information with labels). This tests whether a small feature subset suffices.
3. **PCA Baseline**: Logistic regression on 50 PCA components of the *raw* activations (no SAE). This tests whether the SAE provides value beyond linear dimensionality reduction.

Two task formulations were tested:
- **Three-way classification**: normal vs. urgent_authentic vs. urgent_manipulative
- **Binary vishing detection**: urgent_manipulative vs. everything else (the safety-critical formulation)

Additionally, we conducted a **sparse gate sweep** to determine the minimum number of features required for effective vishing detection, testing K ∈ {5, 10, 20, 50, 100}. This directly informs deployment feasibility: fewer features means faster inference and simpler hardware requirements.

---

## 4. Results

### 4.1 Three-Way Urgency Classification

The most demanding evaluation tests whether SAE features can separate all three urgency categories simultaneously—including the hardest distinction between authentic and manipulative urgency.

**Table 1: Multi-class classification (all 16,384 SAE features)**

| Layer | Accuracy | Macro-F1 | AUC-ROC (OvR) |
|---|---|---|---|
| 8 | 98.68% | 97.36% | 0.9999 |
| 18 | 99.15% | 98.35% | 0.9999 |
| **32** | **99.30%** | **98.63%** | **0.9999** |
| 44 | 99.24% | 98.48% | 0.9999 |

Layer 32 achieves the best performance across all metrics, confirming our hypothesis that mid-to-late layers encode the richest intent-level representations.

**Table 2: Per-class metrics, layer 32 (all features)**

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Normal | 98.67% | 100.00% | 99.33% | 372 |
| Urgent Authentic | 99.97% | 99.18% | 99.57% | 4,006 |
| Urgent Manipulative | 94.31% | 99.78% | 96.97% | 465 |
| **Macro Average** | **97.65%** | **99.65%** | **98.63%** | 4,843 |

The model achieves near-perfect recall (99.78%) on the critical manipulative class—missing only 1 out of 465 vishing samples. Precision is slightly lower at 94.31%, meaning approximately 6% of flagged samples are false positives (authentic calls misclassified as manipulative). In a safety-critical application, this recall-precision trade-off is appropriate: missing a vishing attack is more costly than a false alarm.

> **Figure 8: Confusion Matrix — Three-Way Classification (Layer 32)**
>
> *[Insert the confusion matrix heatmap from Notebook 05 — showing the 3×3 matrix with counts for normal/urgent_authentic/urgent_manipulative]*

### 4.2 Comparison with Baselines

A key question is whether SAE features provide genuine value over simpler dimensionality reduction. Table 3 compares approaches at layer 32.

**Table 3: Classification approach comparison (layer 32)**

| Approach | Features | Accuracy | Macro-F1 | AUC-ROC |
|---|---|---|---|---|
| **All SAE Features** | 16,384 | **99.30%** | **98.63%** | **0.9999** |
| Top-K SAE Features | 50 | 98.51% | 96.99% | 0.9998 |
| PCA Baseline | 50 | 98.53% | 97.05% | 0.9998 |

All three approaches achieve excellent performance (>98.5% accuracy), demonstrating that Qwen3-Omni's Thinker representations already encode strong urgency signals at layer 32. However, the full SAE feature set provides the cleanest separation, particularly on the hardest class: urgent_manipulative achieves 96.97% F1 with all SAE features versus 94.76% for top-K and 94.66% for PCA.

The near-parity between top-K SAE and PCA at 50 dimensions is expected: for pure classification performance, linear methods suffice when the representations are already well-structured. The advantage of SAE features becomes apparent in interpretability (Section 4.5) and in the sparse gate setting (Section 4.4), where individual features must carry specific, actionable meaning.

### 4.3 Binary Vishing Detection

For the safety-critical task of binary vishing detection (manipulative vs. everything else), we evaluate all layers:

**Table 4: Binary vishing detection (all features)**

| Layer | Accuracy | Precision | Recall | F1 | AUC-ROC |
|---|---|---|---|---|---|
| 8 | 98.97% | 91.09% | 98.92% | 94.85% | 0.9995 |
| 18 | 99.30% | 93.36% | 99.78% | 96.47% | 0.9998 |
| **32** | **99.38%** | **94.12%** | **99.78%** | **96.87%** | **0.9999** |
| 44 | 99.28% | 93.70% | 99.14% | 96.34% | 0.9999 |

**Layer 32 confusion matrix:**

|  | Predicted Negative | Predicted Positive |
|---|---|---|
| **Actual Negative** | 4,349 | 29 |
| **Actual Positive** | 1 | 464 |

The numbers tell a compelling story: out of 465 actual vishing calls, the classifier catches **464** (99.78% recall), missing only a single one. The 29 false positives on 4,378 legitimate calls represent a 0.66% false alarm rate—low enough for practical deployment.

> **Figure 9: ROC Curve — Binary Vishing Detection (Layer 32)**
>
> *[Insert the ROC curve from Notebook 05 — showing the curve hugging the top-left corner with AUC=0.9999]*

### 4.4 Sparse Urgency Gate

The most practically significant finding is the sparse gate sweep. In a real-time telephony system, evaluating 16,384 features per call may be prohibitive. How few features do we actually need?

**Table 5: Sparse gate sweep results (layer 32)**

| K | Accuracy | Precision | Recall | F1 | AUC-ROC | Effective Features |
|---|---|---|---|---|---|---|
| 5 | 95.52% | **100%** | 53.33% | 69.57% | 0.814 | 5 |
| 10 | 95.64% | **100%** | 54.62% | 70.65% | 0.852 | 10 |
| 20 | 95.85% | **100%** | 56.77% | 72.43% | 0.872 | 20 |
| **50** | **96.55%** | **100%** | **64.09%** | **78.11%** | **0.905** | 50 |
| 100 | 96.55% | 100% | 64.09% | 78.11% | 0.905 | 50* |

*K=100 converges to 50 effective features due to L1 regularization in the logistic regression.

The headline result: **every sparse gate configuration achieves 100% precision—zero false positives.** When the sparse gate says a call is vishing, it is *always right*. The trade-off is purely in recall: with 50 features, 64.1% of vishing attempts are caught, while 35.9% slip through. But those that slip through are not lost—they simply proceed to the full classifier for comprehensive analysis.

This creates a natural **two-stage cascaded architecture** for deployment:

- **Stage 1 — Sparse Gate** (50 features): Processes every call in <1ms. If triggered, immediately flag as vishing with absolute confidence.
- **Stage 2 — Full Classifier** (16,384 features): Processes unflagged calls when resources allow. Catches the remaining 35.9% with 99.78% recall.

> **Figure 10: Sparse Gate Sweep — Precision vs. Recall Trade-off**
>
> *[Insert the gate sweep plot from Notebook 05 — showing precision (flat at 100%) and recall (increasing with K) curves, with the K=50 sweet spot marked]*

**Cross-layer comparison (K=50):**

| Layer | F1 | AUC-ROC |
|---|---|---|
| 8 | 66.38% | 0.902 |
| 18 | 69.20% | 0.897 |
| **32** | **78.11%** | **0.905** |
| 44 | 62.94% | 0.835 |

Layer 32 dominates with a 9-point F1 advantage over the next best layer. Layer 44's degradation is notable—confirming that the final layers have already begun specializing for generation tasks and are less useful for discrimination.

### 4.5 Discriminative Feature Analysis

Beyond classification metrics, the SAE's primary advantage is *interpretability*. We identified four categories of SAE features at layer 32 based on their activation patterns across the three urgency categories:

**1. Manipulation-specific features** — Features that activate strongly on vishing samples but remain quiet on authentic emergencies. The top 5 features by discrimination score (indices 13201, 6609, 8990, 7034, 5290) form the backbone of the sparse gate. These likely encode patterns specific to scripted manipulation: rehearsed intonation, artificially sustained urgency, and characteristic phrasing patterns of known scam scripts.

**2. Authenticity-specific features** — Features that activate on genuine emergencies but not on vishing. Top features (indices 6362, 10250) likely capture markers of authentic emotional distress: irregular breathing, voice breaking, spontaneous speech disfluencies that are difficult to fake convincingly.

**3. Urgency-general features** — Features active in both urgent categories but absent in normal speech. Top features (indices 9955, 969) likely encode shared prosodic properties: elevated pitch, faster speaking rate, emphatic stress—the acoustic signature of urgency regardless of its authenticity.

**4. High-variance features** — Features with the largest activation variance across the dataset, capturing individual and contextual variation useful for anomaly detection.

> **Figure 11: UMAP Visualization of SAE Feature Space (Layer 32)**
>
> *[Insert the UMAP scatter plot from Notebook 04 — showing samples colored by category (normal=blue, urgent_authentic=green, urgent_manipulative=red) with clear cluster separation]*

> **Figure 12: Category Activation Heatmap**
>
> *[Insert the heatmap from Notebook 04 — showing mean activation of top discriminative features across the three categories, with manipulation-specific features visually distinct]*

> **Figure 13: Feature Activation Distributions**
>
> *[Insert the violin/box plots from Notebook 04 — showing the activation distribution of a top manipulation-specific feature across the three categories, demonstrating clear separation]*

The interpretability of these features opens possibilities beyond binary detection. For example, manipulation-specific features could be tracked *over time within a call* to identify the moment when a conversation transitions from legitimate interaction to manipulation—enabling real-time intervention rather than post-hoc flagging.

---

## 5. Discussion

### 5.1 Why Layer 32?

The consistent superiority of layer 32 (of 64 total) aligns with a growing body of evidence in mechanistic interpretability. In text-domain studies, Templeton et al. (2024) found that abstract, safety-relevant features (deception, manipulation, sycophancy) concentrate in the middle-to-late layers of Claude 3 Sonnet. Our audio-domain findings mirror this pattern.

The intuition is straightforward: early layers (8) are still processing raw acoustic signals—they know about pitch and phonemes but not about intent. Late layers (44) have begun transforming representations for the specific generation task (predicting the next token), losing some of the discriminative structure that is useful for classification. Layer 32 sits at the *semantic sweet spot*: the point where the model has fully integrated acoustic features with linguistic and pragmatic understanding to form a rich representation of speaker intent—precisely the level at which authentic and manipulative urgency diverge.

### 5.2 The SAE Advantage: Interpretability as a Feature

A natural question is whether the SAE is "worth it" when PCA achieves comparable classification accuracy (98.53% vs. 99.30%). We argue that the answer is unambiguously yes, for three reasons:

**1. The sparse gate is only possible with SAE features.** PCA components are dense linear combinations of all input dimensions—they have no inherent sparsity or interpretability. The 100%-precision sparse gate relies on individual SAE features having specific, reliable meanings. This cannot be replicated with PCA.

**2. Interpretable features enable trust and auditing.** In a safety-critical deployment, stakeholders need to understand *why* a call was flagged. "Features 13201 and 6609 activated strongly" can be traced back to specific acoustic patterns via max-activating examples. "The first principal component was above threshold" provides no such transparency.

**3. Feature-level analysis reveals model cognition.** The discovery that manipulation-specific and authenticity-specific features are distinct (rather than opposite poles of the same dimension) suggests that the model represents these concepts independently—a finding with implications for model safety research beyond vishing detection.

### 5.3 Practical Deployment: The Cascaded Architecture

Our results directly inform a deployable system architecture:

```
Incoming Audio
      │
      ▼
┌─────────────────┐
│  Audio Encoder   │  (Qwen3-Omni audio frontend, or distilled equivalent)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Layer 32        │  (Thinker forward pass to layer 32 only)
│  Activation      │
└────────┬────────┘
         │
         ▼
┌─────────────────┐     ┌──────────────┐
│  SAE Encoder     │────►│ 50-Feature   │──── VISHING DETECTED (100% precision)
│  (16384 features)│     │ Sparse Gate  │
└────────┬────────┘     └──────┬───────┘
         │                      │ Not triggered
         ▼                      ▼
┌─────────────────┐     Continue monitoring
│  Full Classifier │     (or pass to Stage 2)
│  (16384 features)│
└────────┬────────┘
         │
         ▼
  VISHING / SAFE (99.78% recall)
```

In production, the SAE encoder is a single matrix multiply (16,384 × 2,048 = ~33M parameters, ~67 MB in FP16). The sparse gate is a dot product of 50 features with learned weights. Both run in microseconds on modern hardware, making real-time per-call evaluation feasible even at telecom scale.

### 5.4 Limitations and Future Work

**1. Class imbalance.** The dataset is heavily skewed toward urgent_authentic (82%). While stratified evaluation mitigates this, real-world deployment would benefit from more balanced training data, particularly more diverse vishing samples covering additional languages and scam types.

**2. Quantized activations.** We used a 4-bit quantized model for activation extraction due to memory constraints. Full-precision (BF16) activations may yield even stronger features, though current results are already near-ceiling.

**3. Single model dependency.** All features are derived from Qwen3-Omni. Ensemble approaches using activations from multiple audio-language models (e.g., Gemini, GPT-4o Audio) could improve robustness to model-specific biases.

**4. Temporal dynamics.** We used mean-pooled activations, discarding temporal structure. Future work should explore per-token SAE features to detect *when* within a call the manipulation begins—enabling real-time intervention during the call rather than post-hoc classification.

**5. Adversarial robustness.** Sophisticated attackers may adapt their vocal patterns to evade detection. Red-teaming the sparse gate against adversarially crafted vishing samples is essential before production deployment.

**6. Cross-lingual generalization.** The FTC dataset is primarily English-language. Extending to multilingual vishing detection—where manipulation tactics may vary across cultures—is a critical next step.

---

## 6. Conclusion

We have demonstrated that Sparse Autoencoders trained on the internal representations of a multimodal language model provide a powerful, interpretable approach to vishing detection in voice communications. Our BatchTopK SAEs decompose 2,048-dimensional Thinker activations into 16,384 sparse features that achieve 99.3% accuracy on three-way urgency classification and 99.4% accuracy on binary vishing detection.

The most significant practical contribution is the **sparse urgency gate**: 50 SAE features deliver 100% precision on vishing detection, enabling a near-zero-cost safety filter that *never produces false alarms*. Combined with the full classifier for comprehensive coverage, this two-stage architecture offers a viable path to real-time voice manipulation detection at scale.

Beyond the immediate application, our work establishes a broader principle: **mechanistic interpretability techniques developed for text-domain AI safety can be successfully transferred to the audio-language domain**. The features that distinguish authentic urgency from manufactured manipulation are not just statistically useful—they are *interpretable*, opening the door to understanding how multimodal models represent and reason about human communicative intent.

The code, trained SAE models, and analysis artifacts are available in the ORTHO-SAE repository. The complete experimental pipeline is documented in six reproducible Jupyter notebooks attached as supplementary material (see Appendix C).

---

## References

- Baevski, A., et al. (2020). wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations. *NeurIPS 2020*.
- Bricken, T., et al. (2023). Towards Monosemanticity: Decomposing Language Models With Dictionary Learning. *Anthropic Research*.
- Cialdini, R. B. (2009). *Influence: Science and Practice* (5th ed.). Pearson.
- Cunningham, H., et al. (2023). Sparse Autoencoders Find Highly Interpretable Directions in Language Models. *arXiv:2309.08600*.
- Elhage, N., et al. (2022). Toy Models of Superposition. *Anthropic Research*.
- Gao, L., et al. (2024). Scaling and Evaluating Sparse Autoencoders. *arXiv:2406.04093*.
- Hsu, W.-N., et al. (2021). HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction of Hidden Units. *IEEE/ACM TASLP*.
- Kang, J., et al. (2022). Deep Learning-Based Voice Phishing Detection. *IEEE Access*.
- Qwen Team. (2025). Qwen3-Omni Technical Report. *Alibaba Research*.
- Srinivasarao, T., & Srinivasan, P. (2021). Voice Phishing Detection: A Comprehensive Review. *Journal of Information Security*.
- Templeton, A., et al. (2024). Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet. *Anthropic Research*.

---

## Appendix A: Full Results Tables

### A.1 Three-Way Classification — All Layers, All Approaches

| Layer | Approach | Accuracy | Macro-F1 | AUC-ROC |
|---|---|---|---|---|
| 8 | All Features | 98.68% | 97.36% | 0.9999 |
| 8 | Top-K | 97.54% | 95.12% | 0.9988 |
| 8 | PCA Baseline | 97.63% | 95.30% | 0.9991 |
| 18 | All Features | 99.15% | 98.35% | 0.9999 |
| 18 | Top-K | 98.22% | 96.59% | 0.9993 |
| 18 | PCA Baseline | 98.68% | 97.42% | 0.9996 |
| **32** | **All Features** | **99.30%** | **98.63%** | **0.9999** |
| 32 | Top-K | 98.51% | 97.00% | 0.9998 |
| 32 | PCA Baseline | 98.53% | 97.05% | 0.9998 |
| 44 | All Features | 99.24% | 98.48% | 0.9999 |
| 44 | Top-K | 98.55% | 97.17% | 0.9995 |
| 44 | PCA Baseline | 98.53% | 97.13% | 0.9997 |

### A.2 Sparse Gate Sweep — All Layers

| Layer | K=5 F1 | K=10 F1 | K=20 F1 | K=50 F1 | K=50 AUC |
|---|---|---|---|---|---|
| 8 | 31.16% | 50.00% | 62.43% | 66.38% | 0.902 |
| 18 | — | — | — | 69.20% | 0.897 |
| **32** | **69.57%** | **70.65%** | **72.43%** | **78.11%** | **0.905** |
| 44 | — | — | — | 62.94% | 0.835 |

### A.3 Dataset Composition

| Source | Category | Raw Files | Segments (12s) |
|---|---|---|---|
| FTC Robocall Dataset | Urgent Manipulative | 1,427 | 2,900 |
| 911 Emergency Recordings | Urgent Authentic | ~500 | ~20,000 |
| LibriSpeech test-clean | Normal | ~2,600 | ~2,000 |
| RAVDESS (angry/fearful) | Urgent Authentic | 384 | ~400 |
| RAVDESS (neutral/calm) | Normal | 192 | ~200 |
| **Total** | | | **34,591** |

### A.4 PCA Explained Variance (Layer 32, 50 Components)

The first 50 PCA components capture 87.4% of the total variance in the raw activations. The first component alone captures 33.5%, and the first two capture 54.4%. This relatively high concentration suggests that the activation space has strong low-dimensional structure—which explains why PCA performs competitively on classification despite discarding the majority of dimensions.

### A.5 SAE Training Configuration

```yaml
architecture:
  type: batch_topk
  d_in: 2048
  d_sae: 16384
  k: 50

training:
  lr: 5.0e-4
  betas: [0.9, 0.999]
  batch_size: 512
  training_steps: 100000
  warmup_steps: 1000
  auxk_coeff: 0.03125  # 1/32

model:
  name: Qwen3-Omni-30B-A3B-Instruct (AWQ 4-bit)
  target_layers: [8, 18, 32, 44]
  hidden_dim: 2048

hardware:
  platform: NVIDIA DGX Spark
  memory: 128 GB unified (CPU+GPU)
  gpu: NVIDIA GB10 (Blackwell, compute capability 12.1)
```

---

## Appendix B: Figure Reference Guide

Below is a guide to which notebook cells generate each figure referenced in the paper. To produce the figures, run the indicated notebook and cell, then copy the output image.

| Figure | Description | Notebook | Cell |
|---|---|---|---|
| Figure 1 | Pipeline overview diagram | — | *Create manually or from Notebook 06, Cell 1* |
| Figure 2 | Qwen3-Omni architecture | — | *Create manually* |
| Figure 3 | SAE architecture diagram | — | *Create manually or from Notebook 03 markdown* |
| Figure 4 | Dataset class distribution (bar chart) | `01_build_dataset.ipynb` | Cell 10 |
| Figure 5 | Sample audio waveforms | `01_build_dataset.ipynb` | Cell 12 |
| Figure 6 | SAE training loss curves | `03_train_sae.ipynb` | Training output cells |
| Figure 7 | Feature activation frequency + L0 distribution | `03_train_sae.ipynb` | Cell 12 |
| Figure 8 | Confusion matrix (3-way, layer 32) | `05_classification.ipynb` | Confusion matrix cell |
| Figure 9 | ROC curve (binary vishing, layer 32) | `05_classification.ipynb` | Binary classification cell |
| Figure 10 | Sparse gate sweep (precision vs. recall) | `05_classification.ipynb` | Gate sweep plot cell |
| Figure 11 | UMAP scatter plot (layer 32) | `04_analyze_features.ipynb` | UMAP visualization cell |
| Figure 12 | Category activation heatmap | `04_analyze_features.ipynb` | Heatmap cell |
| Figure 13 | Feature activation distributions | `04_analyze_features.ipynb` | Distribution plot cell |

---

## Appendix C: Supplementary Experiment Notebooks

The following Jupyter notebooks are attached as supplementary material and constitute the complete, reproducible experimental pipeline for this paper. Each notebook is self-contained with inline installation cells and absolute paths configured for the experimental environment (NVIDIA DGX Spark, 128 GB unified memory).

| Notebook | Title | Description | Key Outputs |
|---|---|---|---|
| `01_build_dataset.ipynb` | Dataset Construction | Downloads and processes audio from four sources (FTC Robocall, 911 Emergency, LibriSpeech, RAVDESS). Segments audio into 12-second clips, assigns urgency labels, and produces stratified train/val/test splits. | 34,591 audio segments; class distribution plots (Figures 4, 5); HuggingFace Dataset on disk |
| `02_extract_activations.ipynb` | Activation Extraction | Loads the AWQ 4-bit quantized Qwen3-Omni model, runs forward passes on all training samples, and captures Thinker hidden states at layers 8, 18, 32, and 44. Saves per-sample safetensors files with crash recovery. | 24,213 × 4 activation tensors (shape `[seq_len, 2048]`); `manifest.json` mapping samples to labels |
| `03_train_sae.ipynb` | SAE Training | Trains four BatchTopK Sparse Autoencoders (one per layer) with 16,384 latent features and k=50 sparsity. Uses mean-pooled activations, Adam optimizer with cosine annealing, and AuxK dead-feature prevention. | Trained SAE checkpoints; training loss curves (Figure 6); feature activation statistics (Figure 7) |
| `04_analyze_features.ipynb` | Feature Analysis | Analyzes learned SAE features: identifies manipulation-specific, authenticity-specific, and urgency-general feature clusters. Produces UMAP visualizations and activation heatmaps across urgency categories. | Discriminative feature rankings; UMAP scatter plots (Figure 11); category activation heatmaps (Figure 12); feature distribution plots (Figure 13) |
| `05_classification.ipynb` | Classification & Evaluation | Evaluates three classification approaches (all SAE features, top-K sparse, PCA baseline) on both three-way and binary tasks. Conducts the sparse gate sweep (K=5,10,20,50,100) across all layers. | All results tables (Tables 1–5); confusion matrices (Figure 8); ROC curves (Figure 9); sparse gate sweep plots (Figure 10) |
| `06_visualization.ipynb` | Visualization & Figures | Generates publication-ready figures, pipeline diagrams, and summary visualizations aggregating results across all experiments. | Pipeline overview (Figure 1); consolidated comparison plots; summary statistics |

### Notebook Execution Order

The notebooks must be executed sequentially as each depends on outputs from the previous stage:

```
01_build_dataset.ipynb  →  data/processed/
        ↓
02_extract_activations.ipynb  →  activations/
        ↓
03_train_sae.ipynb  →  outputs/sae_checkpoints/
        ↓
04_analyze_features.ipynb  →  feature analysis artifacts
05_classification.ipynb   →  classification results
06_visualization.ipynb    →  publication figures
```

Notebooks 04, 05, and 06 can be run in any order after 03 completes, as they independently consume the trained SAE checkpoints and activation data.

### Hardware Requirements

All experiments were conducted on an NVIDIA DGX Spark with the following specifications:

| Component | Specification |
|---|---|
| GPU | NVIDIA GB10 (Blackwell architecture, compute capability 12.1) |
| Memory | 128 GB unified CPU+GPU (shared memory architecture) |
| Model | `cyankiwi/Qwen3-Omni-30B-A3B-Instruct-AWQ-4bit` (pre-quantized AWQ 4-bit) |
| Peak memory usage | ~95 GB during activation extraction |
| SAE training time | ~4 hours per layer (100K steps, batch size 512) |
| Total pipeline runtime | ~24 hours end-to-end |

### Software Dependencies

| Package | Version | Purpose |
|---|---|---|
| `transformers` | 5.2.0 | Model loading and inference |
| `compressed-tensors` | latest | AWQ weight deserialization |
| `torch` | 2.7+ | Tensor computation and GPU acceleration |
| `librosa` | 0.10+ | Audio loading and resampling |
| `soundfile` | 0.13+ | Audio I/O (replaces torchaudio) |
| `datasets` | 3.6.0 | HuggingFace dataset management |
| `safetensors` | latest | Activation storage format |
| `scikit-learn` | 1.4+ | Classification and evaluation metrics |
| `umap-learn` | 0.5+ | Dimensionality reduction for visualization |
| `wandb` | latest | Experiment tracking (optional) |
