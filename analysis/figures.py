"""Figures 2 and 3 of the article, drawn from the section-level score file.

Usage: python analysis/figures.py scores_corrected.xlsx figures/
The composite score is 0.3 x METEOR + 0.3 x ROUGE-L + 0.4 x rescaled BERTScore
(negative rescaled values set to 0). It is a visual summary only.
"""
import sys, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

SCORES = sys.argv[1] if len(sys.argv) > 1 else "scores_corrected.xlsx"
OUT = sys.argv[2] if len(sys.argv) > 2 else "figures"
os.makedirs(OUT, exist_ok=True)

BASELINE = 0.8312  # roberta-large (layer 17) English F1 baseline used by bert-score
MODELS = [("GPT4omini", "GPT-4o-mini"), ("GeminiPro", "Gemini Pro"), ("Mistral", "Mistral")]
ABBR = ["PP", "CI", "RI", "TI", "PS", "PC", "HI", "CM", "CMS", "PT", "PTC", "AS", "ID", "RT", "CD", "AP", "NS"]
DOMAINS = [("Identifying Information", ["PP", "CI", "RI", "TI", "PS"]),
           ("Chief Concerns and Clinical Details", ["PC", "HI", "CMS"]),
           ("Assessment and Analysis", ["CD", "PT", "PTC", "AS", "ID", "RT"]),
           ("Risk Identification", ["CM"]),
           ("Evaluation of Progress and Action Plan", ["AP", "NS"])]
DOM_ABBR = ["II", "CC", "AA", "RI", "EP"]

# colourblind-safe categorical colours (validated: worst CVD dE 12.6) + hatches as second encoding
C_MODEL = ["#257de0", "#f47230", "#00b894"]
C_METRIC = ["#6a4ce2", "#f2a600", "#ee7fac"]
HATCH = ["", "///", "..."]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "hatch.linewidth": 0.5, "hatch.color": "white", "savefig.dpi": 300})

df = pd.read_excel(SCORES)
df["setting"] = np.where(df.model.str.contains("oneshot"), "oneshot", "zeroshot")
df["m"] = df.model.str.extract(r"([A-Za-z0-9_]+?)_doctors")[0]
df["bert_rescaled"] = (df.bertscore - BASELINE) / (1 - BASELINE)
df["composite"] = 0.3 * df.meteor + 0.3 * df.rougel + 0.4 * df.bert_rescaled.clip(lower=0)
one = df[df.setting == "oneshot"]

def series(model, col):
    v = one[one.m == model][col].to_numpy()
    assert len(v) == 17, (model, len(v))
    return dict(zip(ABBR, v))

def bars(ax, groups, values, colors, labels, width=None):
    n = len(values); x = np.arange(len(groups)); w = width or min(0.26, 0.8 / n)
    for i, (v, c) in enumerate(zip(values, colors)):
        ax.bar(x + (i - (n - 1) / 2) * w, v, w * 0.9, color=c, hatch=HATCH[i], edgecolor="white", linewidth=0.6,
               label=labels[i], zorder=3)
    ax.set_xticks(x); ax.set_xticklabels(groups)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0); ax.set_axisbelow(True)
    ax.tick_params(length=0)

# ------------------------------------------------------------------ Figure 2
comp = {m: series(m, "composite") for m, _ in MODELS}
ymax = max(max(c.values()) for c in comp.values())
ymax = np.ceil(ymax * 10) / 10
fig, axes = plt.subplots(2, 3, figsize=(11, 6.6))
for k, (ax, (title, secs)) in enumerate(zip(axes.flat, DOMAINS)):
    bars(ax, secs, [[comp[m][s] for s in secs] for m, _ in MODELS], C_MODEL, [n for _, n in MODELS])
    ax.set_title(f"({'abcdef'[k]}) {title}", loc="left", fontsize=9.5, fontweight="bold", color=INK)
    pad = max(0, 5 - len(secs)) / 2
    ax.set_ylim(0, ymax); ax.set_xlim(-0.6 - pad, len(secs) - 0.4 + pad)
ax = axes.flat[5]
bars(ax, DOM_ABBR, [[np.mean([comp[m][s] for s in secs]) for _, secs in DOMAINS] for m, _ in MODELS], C_MODEL,
     [n for _, n in MODELS])
ax.set_title("(f) Mean by iCARE domain", loc="left", fontsize=9.5, fontweight="bold", color=INK); ax.set_ylim(0, ymax)
for ax in axes[:, 0]: ax.set_ylabel("Composite score")
h, l = axes.flat[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper right", ncol=3, frameon=False, bbox_to_anchor=(0.99, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.95))
for ext in ("png", "pdf"): fig.savefig(os.path.join(OUT, f"Figure2.{ext}"))
plt.close(fig)

# ------------------------------------------------------------------ Figure 3
fig = plt.figure(figsize=(11, 8.2))
gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.18)
metrics = [("meteor", "METEOR"), ("rougel", "ROUGE-L"), ("bert_rescaled", "BERTScore (rescaled)")]
vals = {m: [series(m, c) for c, _ in metrics] for m, _ in MODELS}
lo = min(min(d.values()) for v in vals.values() for d in v); hi = max(max(d.values()) for v in vals.values() for d in v)
lo = np.floor(min(lo, 0) * 10) / 10; hi = np.ceil(hi * 10) / 10
for k, (m, name) in enumerate(MODELS):
    ax = fig.add_subplot(gs[k // 2, k % 2])
    bars(ax, ABBR, [[d[s] for s in ABBR] for d in vals[m]], C_METRIC, [n for _, n in metrics], width=0.27)
    ax.axhline(0, color=MUTED, linewidth=0.8, zorder=4)
    ax.set_ylim(lo, hi); ax.set_xlim(-0.7, 16.7); ax.set_ylabel("Score")
    ax.set_title(f"({'abc'[k]}) {name}", loc="left", fontsize=9.5, fontweight="bold", color=INK)
    ax.tick_params(axis="x", labelsize=7.5)
    if k == 0: ax.legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.22), fontsize=8.5)

ax = fig.add_subplot(gs[1, 1], projection="polar")
ang = np.linspace(0, 2 * np.pi, 17, endpoint=False)
STYLE = [("-", "o"), ("--", "s"), (":", "^")]
for (m, name), c, (ls, mk) in zip(MODELS, C_MODEL, STYLE):
    v = [comp[m][s] for s in ABBR]
    ax.plot(np.r_[ang, ang[0]], np.r_[v, v[0]], color=c, linestyle=ls, linewidth=1.6, marker=mk, markersize=5,
            markeredgecolor="white", markeredgewidth=0.8, label=name, zorder=3)
ax.set_theta_offset(np.pi / 2); ax.set_theta_direction(-1)
ax.set_xticks(ang); ax.set_xticklabels(ABBR, fontsize=8, color=INK)
rmax = np.ceil(max(max(c.values()) for c in comp.values()) * 10) / 10
ax.set_ylim(0, rmax); ax.set_yticks(np.arange(0.2, rmax + 1e-9, 0.2)); ax.set_rlabel_position(8)
ax.tick_params(axis="y", labelsize=7, colors=MUTED)
ax.grid(color=GRID, linewidth=0.6); ax.spines["polar"].set_color(GRID)
ax.set_title("(d) Composite score, all three models", loc="left", fontsize=9.5, fontweight="bold", color=INK, pad=18)
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.05), fontsize=8.5)
for ext in ("png", "pdf"): fig.savefig(os.path.join(OUT, f"Figure3.{ext}"), bbox_inches="tight")
plt.close(fig)
print("figures written to", OUT)
