"""
Generate a publication-quality ORTHO-SAE pipeline overview diagram (Figure 1).
Shows the four-stage pipeline: Dataset Construction → Activation Extraction →
SAE Training → Classification & Analysis.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

# ── Style ──────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9,
    "axes.linewidth": 0.5,
    "text.usetex": False,
    "mathtext.fontset": "cm",
})

fig, ax = plt.subplots(figsize=(10.0, 5.5), dpi=300)
ax.set_xlim(0, 14)
ax.set_ylim(0, 7.5)
ax.axis("off")

# ── Colour palette ─────────────────────────────────────────────────────
C_STAGE1 = "#3B82F6"   # blue — dataset
C_STAGE2 = "#8B5CF6"   # purple — extraction
C_STAGE3 = "#10B981"   # green — SAE training
C_STAGE4 = "#F59E0B"   # amber — classification
C_ACCENT = "#E8453C"   # red — key results
C_BG     = "#F8FAFC"   # light background
C_ARROW  = "#1E293B"   # dark slate

def rounded_box(x, y, w, h, label, color, fontsize=8, fontweight="normal",
                text_color="white", alpha=1.0, edgecolor=None, linestyle="-"):
    ec = edgecolor or color
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06",
                         facecolor=color, edgecolor=ec, linewidth=1.0,
                         alpha=alpha, linestyle=linestyle)
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
            fontsize=fontsize, fontweight=fontweight, color=text_color,
            linespacing=1.3)
    return box

def stage_header(x, y, w, num, title, color):
    """Draw a stage header banner."""
    box = FancyBboxPatch((x, y), w, 0.45, boxstyle="round,pad=0.06",
                         facecolor=color, edgecolor=color, linewidth=1.5)
    ax.add_patch(box)
    ax.text(x + w / 2, y + 0.225, f"Stage {num}: {title}",
            ha="center", va="center", fontsize=9, fontweight="bold",
            color="white")

def big_arrow(x1, y1, x2, y2, color=C_ARROW):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.8,
                                connectionstyle="arc3,rad=0"))

def thin_arrow(x1, y1, x2, y2, color=C_ARROW, lw=0.8, ls="-"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls))

# ── Title ──────────────────────────────────────────────────────────────
ax.text(7.0, 7.15,
        "Figure 1: ORTHO-SAE Pipeline Overview",
        ha="center", fontsize=12, fontweight="bold", color="#0F172A")
ax.text(7.0, 6.80,
        "Orthogonal Sparse Feature Decomposition for Vishing Detection",
        ha="center", fontsize=8.5, fontstyle="italic", color="#64748B")

# ============================================================
# STAGE 1: Dataset Construction
# ============================================================
s1_x, s1_w = 0.3, 2.8
stage_header(s1_x, 6.0, s1_w, 1, "Dataset Construction", C_STAGE1)

# Data sources
sources = [
    ("FTC Robocall\n2,900 samples", "#EF4444"),   # red — manipulative
    ("911 Calls + RAVDESS\n24,143 samples", "#22C55E"),   # green — authentic
    ("LibriSpeech + RAVDESS\n2,359 samples", "#3B82F6"),  # blue — normal
]
src_y = 5.35
for i, (lbl, col) in enumerate(sources):
    bx = s1_x + 0.05 + i * 0.93
    rounded_box(bx, src_y, 0.85, 0.55, lbl, col, fontsize=5.5,
                text_color="white", alpha=0.9)

# Category labels
cat_labels = ["Manipulative", "Authentic", "Normal"]
for i, (clbl, col) in enumerate(zip(cat_labels, ["#EF4444", "#22C55E", "#3B82F6"])):
    bx = s1_x + 0.05 + i * 0.93
    ax.text(bx + 0.425, src_y - 0.08, clbl, ha="center", fontsize=5,
            color=col, fontweight="bold")

# Processing box
rounded_box(s1_x + 0.15, 4.5, s1_w - 0.3, 0.45,
            "16 kHz mono | 12s segments | 70/15/15 split",
            "#E2E8F0", fontsize=6, text_color="#334155",
            edgecolor=C_STAGE1)

# Arrow down to total
thin_arrow(s1_x + s1_w / 2, 4.5, s1_x + s1_w / 2, 4.2, color=C_STAGE1)

# Total dataset box
rounded_box(s1_x + 0.4, 3.7, s1_w - 0.8, 0.45,
            "34,591 audio segments\n3 urgency categories",
            C_STAGE1, fontsize=7, fontweight="bold", alpha=0.85)

# ============================================================
# STAGE 2: Activation Extraction
# ============================================================
s2_x, s2_w = 3.7, 3.2
stage_header(s2_x, 6.0, s2_w, 2, "Activation Extraction", C_STAGE2)

# Model box
rounded_box(s2_x + 0.1, 5.2, s2_w - 0.2, 0.65,
            "Qwen3-Omni-30B-A3B\n(AWQ 4-bit, Thinker component)",
            C_STAGE2, fontsize=7, fontweight="bold")

# Layer extraction visualization
layer_y = 4.55
layer_h = 0.5
layer_ids = [8, 18, 32, 44]
layer_descs = ["Acoustic", "Prosodic", "Semantic", "Generative"]
lw_each = (s2_w - 0.4) / 4

for i, (lid, desc) in enumerate(zip(layer_ids, layer_descs)):
    lx = s2_x + 0.15 + i * lw_each
    is_best = (lid == 32)
    col = C_ACCENT if is_best else "#A78BFA"
    fw = "bold" if is_best else "normal"
    rounded_box(lx, layer_y, lw_each - 0.06, layer_h,
                f"Layer {lid}\n{desc}", col, fontsize=6,
                fontweight=fw, text_color="white")
    # Arrow from model to layer
    thin_arrow(lx + (lw_each - 0.06) / 2, 5.2,
               lx + (lw_each - 0.06) / 2, layer_y + layer_h,
               color=C_STAGE2, lw=0.5)

# Hidden state info
ax.text(s2_x + s2_w / 2, layer_y - 0.15,
        r"$h \in \mathbb{R}^{2048}$ (mean-pooled across sequence)",
        ha="center", fontsize=6.5, fontstyle="italic", color="#7C3AED")

# Output
rounded_box(s2_x + 0.4, 3.7, s2_w - 0.8, 0.45,
            "24,213 x 4 activation tensors\n[2048-d] per sample per layer",
            C_STAGE2, fontsize=6.5, fontweight="bold", alpha=0.85)

# ============================================================
# STAGE 3: SAE Training
# ============================================================
s3_x, s3_w = 7.5, 3.0
stage_header(s3_x, 6.0, s3_w, 3, "SAE Training", C_STAGE3)

# SAE architecture overview
sae_blocks = [
    ("Encoder\n$W_{enc} \\cdot h + b_{enc}$", 5.25, 0.55),
    ("BatchTopK\nk = 50 active", 4.55, 0.55),
    ("Decoder\nunit-norm columns", 3.85, 0.55),
]
for lbl, by, bh in sae_blocks:
    rounded_box(s3_x + 0.2, by, s3_w - 0.4, bh,
                lbl, C_STAGE3, fontsize=6.5, text_color="white", alpha=0.85)

# Arrows between blocks
for i in range(len(sae_blocks) - 1):
    y1 = sae_blocks[i][1]
    y2 = sae_blocks[i + 1][1] + sae_blocks[i + 1][2]
    thin_arrow(s3_x + s3_w / 2, y1, s3_x + s3_w / 2, y2 + 0.02,
               color=C_STAGE3, lw=0.6)

# Config annotation
config_text = ("$d_{in}$=2,048  $d_{sae}$=16,384\n"
               "100K steps | batch 512 | AuxK loss")
ax.text(s3_x + s3_w / 2, 3.55, config_text,
        ha="center", fontsize=5.5, color="#065F46",
        fontstyle="italic", linespacing=1.4,
        bbox=dict(boxstyle="round,pad=0.15", facecolor="#ECFDF5",
                  edgecolor=C_STAGE3, linewidth=0.5))

# Output
rounded_box(s3_x + 0.3, 2.85, s3_w - 0.6, 0.45,
            "4 trained SAEs\n16,384 sparse features each",
            C_STAGE3, fontsize=6.5, fontweight="bold", alpha=0.85)

# ============================================================
# STAGE 4: Classification & Analysis
# ============================================================
s4_x, s4_w = 11.0, 2.7
stage_header(s4_x, 6.0, s4_w, 4, "Classification", C_STAGE4)

# Classification methods
methods = [
    ("All Features\n16,384-d logistic reg.", 5.3, 0.5),
    ("Top-K Sparse\nMI-selected features", 4.65, 0.5),
    ("PCA Baseline\n50 components", 4.0, 0.5),
]
for lbl, by, bh in methods:
    rounded_box(s4_x + 0.15, by, s4_w - 0.3, bh,
                lbl, C_STAGE4, fontsize=6, text_color="white", alpha=0.85)

# Key results box
results_y = 2.85
res_h = 0.95
res_box = FancyBboxPatch((s4_x + 0.08, results_y), s4_w - 0.16, res_h,
                          boxstyle="round,pad=0.08",
                          facecolor="#FEF2F2", edgecolor=C_ACCENT,
                          linewidth=1.5)
ax.add_patch(res_box)

ax.text(s4_x + s4_w / 2, results_y + res_h - 0.12,
        "Key Results", ha="center", fontsize=7,
        fontweight="bold", color=C_ACCENT)
result_lines = [
    "99.3% accuracy (3-way)",
    "99.4% accuracy (binary)",
    "AUC-ROC = 0.9999",
    "100% precision @ 50 features",
]
for i, line in enumerate(result_lines):
    ax.text(s4_x + s4_w / 2, results_y + res_h - 0.32 - i * 0.17,
            line, ha="center", fontsize=6, color="#991B1B",
            fontweight="bold" if i == 3 else "normal")

# ============================================================
# Sparse Urgency Gate (bottom highlight)
# ============================================================
gate_y = 1.4
gate_bg = FancyBboxPatch((2.0, gate_y), 10.0, 0.9,
                          boxstyle="round,pad=0.1",
                          facecolor="#FFF7ED", edgecolor="#EA580C",
                          linewidth=1.5, linestyle="--")
ax.add_patch(gate_bg)

ax.text(7.0, gate_y + 0.72, "Sparse Urgency Gate (Deployment Target)",
        ha="center", fontsize=9, fontweight="bold", color="#EA580C")

gate_items = [
    (2.5, "Input Audio\nReal-time stream"),
    (5.0, "50-Feature SAE\nLayer 32 only"),
    (7.5, "Threshold Gate\n< 1ms inference"),
    (10.0, "Flag / Pass\n100% precision"),
]
for gx, glbl in gate_items:
    rounded_box(gx, gate_y + 0.08, 1.8, 0.52, glbl,
                "#EA580C", fontsize=6, text_color="white", alpha=0.85)
    if gx > 2.5:
        thin_arrow(gx - 0.25, gate_y + 0.34, gx + 0.02, gate_y + 0.34,
                   color="#EA580C", lw=1.0)

# ============================================================
# Inter-stage arrows (big horizontal arrows between output boxes)
# ============================================================
# Stage 1 output → Stage 2 output
big_arrow(s1_x + s1_w - 0.4, 3.92, s2_x + 0.4, 3.92, color="#94A3B8")
# Stage 2 output → Stage 3 output
big_arrow(s2_x + s2_w - 0.4, 3.92, s3_x + 0.3, 3.08, color="#94A3B8")
# Stage 3 output → Stage 4 results
big_arrow(s3_x + s3_w - 0.3, 3.08, s4_x + 0.08, 3.33, color="#94A3B8")

# ============================================================
# Stage numbers in circles (at bottom of each stage column)
# ============================================================
stage_positions = [
    (s1_x + s1_w / 2, C_STAGE1),
    (s2_x + s2_w / 2, C_STAGE2),
    (s3_x + s3_w / 2, C_STAGE3),
    (s4_x + s4_w / 2, C_STAGE4),
]

# ============================================================
# Legend at bottom
# ============================================================
ax.text(7.0, 0.65,
        "Layer 32 (red) consistently dominates across all evaluation settings, "
        "encoding the richest manipulative-intent signal.",
        ha="center", fontsize=7, fontstyle="italic", color="#64748B")
ax.text(7.0, 0.35,
        "Pipeline processes 34,591 audio segments through 4 layers "
        r"$\times$ 16,384 SAE features $\rightarrow$ 3-class urgency prediction.",
        ha="center", fontsize=6.5, color="#94A3B8")

plt.tight_layout(pad=0.2)
plt.savefig("/home/antares/ORTHO_SAE/figures/ortho_sae_pipeline.pdf",
            bbox_inches="tight", dpi=300)
plt.savefig("/home/antares/ORTHO_SAE/figures/ortho_sae_pipeline.png",
            bbox_inches="tight", dpi=300)
print("Saved to figures/ortho_sae_pipeline.{pdf,png}")
