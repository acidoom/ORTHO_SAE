"""
Generate a publication-quality Qwen3-Omni architecture diagram
showing the target extraction layers (8, 18, 32, 44) and SAE pipeline.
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
})

fig, ax = plt.subplots(figsize=(7.0, 4.5), dpi=300)
ax.set_xlim(0, 10)
ax.set_ylim(0, 6.2)
ax.axis("off")

# ── Colour palette ─────────────────────────────────────────────────────
C_AUDIO   = "#4A90D9"   # blue
C_THINKER = "#5B5EA6"   # indigo
C_TALKER  = "#7B8794"   # grey
C_TARGET  = "#E8453C"   # red accent for target layers
C_SAE     = "#2EAF6E"   # green
C_LIGHT   = "#F4F6F8"   # background fills
C_ARROW   = "#333333"

def rounded_box(x, y, w, h, label, color, fontsize=9, fontweight="normal",
                edgecolor=None, text_color="white", alpha=1.0):
    ec = edgecolor or color
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08",
                         facecolor=color, edgecolor=ec, linewidth=1.0, alpha=alpha)
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
            fontsize=fontsize, fontweight=fontweight, color=text_color)
    return box

def arrow(x1, y1, x2, y2, color=C_ARROW, style="-|>", lw=1.0, ls="-"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color, lw=lw, ls=ls))

# ── Audio input ────────────────────────────────────────────────────────
rounded_box(0.3, 4.6, 1.6, 0.7, "Audio\nWaveform", "#6C757D", fontsize=8,
            text_color="white")
ax.text(1.1, 5.55, "Input", ha="center", fontsize=7, fontstyle="italic", color="#555")

# ── Audio Encoder ──────────────────────────────────────────────────────
rounded_box(2.5, 4.6, 1.8, 0.7, "Audio Encoder\n(Whisper-style)", C_AUDIO,
            fontsize=8, fontweight="bold")
arrow(1.95, 4.95, 2.5, 4.95)

# ── Thinker block (main) ──────────────────────────────────────────────
thinker_x, thinker_y = 2.5, 0.55
thinker_w, thinker_h = 1.8, 3.7

# Background box for Thinker
thinker_bg = FancyBboxPatch((thinker_x - 0.05, thinker_y - 0.05),
                             thinker_w + 0.1, thinker_h + 0.10,
                             boxstyle="round,pad=0.12",
                             facecolor="#ECEEF8", edgecolor=C_THINKER,
                             linewidth=1.2, linestyle="-")
ax.add_patch(thinker_bg)
ax.text(thinker_x + thinker_w / 2, thinker_y + thinker_h + 0.22,
        "Thinker (MoE, 64 layers)", ha="center", fontsize=9,
        fontweight="bold", color=C_THINKER)

# Arrow from encoder to thinker
arrow(3.4, 4.55, 3.4, 4.35)

# Draw layer blocks inside Thinker
target_layers = {8: "Early\nacoustic", 18: "Early-mid\nprosodic",
                 32: "Mid-late\nsemantic *", 44: "Late\ngenerative"}
layer_positions = {}  # store y-centres for arrows

n_slots = 6  # visual slots
slot_h = 0.42
gap = 0.10
total_h = n_slots * slot_h + (n_slots - 1) * gap
start_y = thinker_y + (thinker_h - total_h) / 2

# Slots: layers 1-7 (collapsed), 8, 18, 32, 44, 45-64 (collapsed)
slot_labels = [
    (None, "Layers 1–7",  "#B0B7C3"),
    (8,    "Layer 8",      C_TARGET),
    (18,   "Layer 18",     C_TARGET),
    (32,   "Layer 32",     C_TARGET),
    (44,   "Layer 44",     C_TARGET),
    (None, "Layers 45–64", "#B0B7C3"),
]

for i, (layer_id, label, color) in enumerate(slot_labels):
    sy = start_y + (n_slots - 1 - i) * (slot_h + gap)
    tc = "white" if color == C_TARGET else "#333"
    fw = "bold" if color == C_TARGET else "normal"
    rounded_box(thinker_x + 0.12, sy, thinker_w - 0.24, slot_h,
                label, color, fontsize=7, fontweight=fw, text_color=tc)
    if layer_id is not None:
        layer_positions[layer_id] = sy + slot_h / 2

    # Dots between layers to show gaps
    if i in (0, 1, 2, 3):
        dy = sy - gap / 2
        for dot_dx in (-0.15, 0, 0.15):
            ax.plot(thinker_x + thinker_w / 2 + dot_dx, dy, ".",
                    color="#888", markersize=2)

# ── Talker (unused) ───────────────────────────────────────────────────
rounded_box(2.5, 0.0, 1.8, 0.35, "Talker (unused)", C_TALKER,
            fontsize=7, text_color="white", alpha=0.5)
arrow(3.4, 0.5, 3.4, 0.38, color="#999", ls="--")

# ── Extraction arrows → SAE ───────────────────────────────────────────
sae_x = 5.8
extract_labels = {8: "$h^{8}$", 18: "$h^{18}$", 32: "$h^{32}$", 44: "$h^{44}$"}

for layer_id, yc in layer_positions.items():
    # Dashed arrow from layer to right
    end_x = sae_x - 0.05
    ax.annotate("", xy=(end_x, yc), xytext=(thinker_x + thinker_w - 0.12, yc),
                arrowprops=dict(arrowstyle="-|>", color=C_TARGET,
                                lw=0.8, ls="--"))
    # Label on arrow
    mid_x = (thinker_x + thinker_w + end_x) / 2
    ax.text(mid_x, yc + 0.12, extract_labels[layer_id],
            ha="center", fontsize=7, fontstyle="italic", color=C_TARGET)

# ── SAE block ─────────────────────────────────────────────────────────
sae_box_y = 0.55
sae_box_h = 3.7
sae_bg = FancyBboxPatch((sae_x - 0.05, sae_box_y - 0.05),
                         2.3, sae_box_h + 0.10,
                         boxstyle="round,pad=0.12",
                         facecolor="#E8F5EE", edgecolor=C_SAE,
                         linewidth=1.2)
ax.add_patch(sae_bg)
ax.text(sae_x + 1.1, sae_box_y + sae_box_h + 0.22,
        "BatchTopK SAE", ha="center", fontsize=9,
        fontweight="bold", color=C_SAE)

# SAE internals
internal_x = sae_x + 0.15
internal_w = 1.9
items = [
    ("Encoder\n$W_{enc} \\cdot x + b_{enc}$", 3.35, 0.55),
    ("TopK Sparsity\nk = 50 active features", 2.55, 0.55),
    ("Decoder\n$W_{dec} \\cdot z_{sparse} + b_{dec}$", 1.75, 0.55),
    ("Feature Vector\n$d_{sae}$ = 16,384", 0.95, 0.50),
]
for label, iy, ih in items:
    rounded_box(internal_x, sae_box_y + iy - 0.05, internal_w, ih,
                label, C_SAE, fontsize=6.5, text_color="white", alpha=0.85)

# Arrows between SAE internals
for i in range(len(items) - 1):
    y_top = sae_box_y + items[i][1] - 0.05
    y_bot = sae_box_y + items[i + 1][1] + items[i + 1][2] - 0.05
    arrow(internal_x + internal_w / 2, y_top,
          internal_x + internal_w / 2, y_bot + 0.02, color=C_SAE, lw=0.7)

# ── Classifier ─────────────────────────────────────────────────────────
clf_x = sae_x + 0.25
clf_y = 4.85
rounded_box(clf_x, clf_y, 1.5, 0.6,
            "Urgency\nClassifier", "#D4740E", fontsize=8,
            fontweight="bold", text_color="white")
# Arrow from SAE feature to classifier
arrow(sae_x + 1.1, sae_box_y + 0.95 + 0.50, sae_x + 1.1, clf_y,
      color="#D4740E", lw=0.9)
ax.text(sae_x + 1.35, (sae_box_y + 1.45 + clf_y) / 2 + 0.05,
        "50 sparse\nfeatures", fontsize=6.5, fontstyle="italic",
        color="#D4740E", ha="center")

# ── Output labels ──────────────────────────────────────────────────────
out_x = clf_x + 1.7
labels = ["Normal", "Authentic\nEmergency", "Manipulative\n(Vishing)"]
colors_out = ["#2EAF6E", "#4A90D9", "#E8453C"]
for i, (lbl, col) in enumerate(zip(labels, colors_out)):
    oy = clf_y + 0.45 - i * 0.25
    arrow(clf_x + 1.5, clf_y + 0.3, out_x + 0.02, oy, color=col, lw=0.6)
    ax.text(out_x + 0.08, oy, lbl, fontsize=6.5, va="center",
            fontweight="bold", color=col)

# ── Annotation: layer roles ───────────────────────────────────────────
annot_x = 0.15
for layer_id, desc in target_layers.items():
    yc = layer_positions[layer_id]
    ax.text(annot_x, yc, f"L{layer_id}: {desc}", fontsize=6,
            va="center", color=C_TARGET, fontstyle="italic")

# ── Title ──────────────────────────────────────────────────────────────
ax.text(5.0, 5.95,
        "Figure 3: Qwen3-Omni Architecture with Target Extraction Layers",
        ha="center", fontsize=10, fontweight="bold", color="#222")
ax.text(5.0, 5.70,
        r"Hidden states $h \in \mathbb{R}^{2048}$ extracted at layers {8, 18, 32, 44} of the Thinker",
        ha="center", fontsize=7.5, fontstyle="italic", color="#555")

plt.tight_layout(pad=0.3)
plt.savefig("/home/antares/ORTHO_SAE/figures/qwen3_omni_architecture.pdf",
            bbox_inches="tight", dpi=300)
plt.savefig("/home/antares/ORTHO_SAE/figures/qwen3_omni_architecture.png",
            bbox_inches="tight", dpi=300)
print("Saved to figures/qwen3_omni_architecture.{pdf,png}")
