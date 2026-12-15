"""Archived plotting reference; final revision PDFs are supplied in revision_r1/figures/.
Only paths and diagnostic messages were sanitized. No plot was executed for this release.
"""
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[2]
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
CSV_PATH = str(REPO_ROOT / 'evidence/locked_sources/reproduction_inputs/capacity_original_schema.csv')
out_dir = Path(str(REPO_ROOT / 'outputs/revision_plotting/capacity_paper_figs'))
out_dir.mkdir(parents=True, exist_ok=True)
pdf_path = out_dir / 'fig_capacity_heatmap_v2.pdf'
png_path = out_dir / 'fig_capacity_heatmap_v2.png'
df = pd.read_csv(CSV_PATH).copy()
metric_col = 'test_f1_present_mean'
metric_label = 'Macro-F1'
layer_order = [1, 2, 4]
head_order = [2, 4, 8]
embed_order = [64, 128, 256]
plt.rcParams.update({'font.size': 12, 'axes.titlesize': 16, 'axes.labelsize': 15, 'xtick.labelsize': 13, 'ytick.labelsize': 13, 'figure.titlesize': 16, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 300})
fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.5), sharey=True, gridspec_kw={'wspace': 0.12})
vmin = 0.85
vmax = 0.95
norm = Normalize(vmin=vmin, vmax=vmax)
cmap = plt.get_cmap('YlGnBu')
last_im = None
for ax, d_model in zip(axes, embed_order):
    sub = df[df['d_model'] == d_model].copy()
    mat = []
    for L in layer_order:
        row = []
        for H in head_order:
            vals = sub[(sub['n_layers'] == L) & (sub['n_heads'] == H)][metric_col].values
            row.append(float(vals[0]) if len(vals) else float('nan'))
        mat.append(row)
    im = ax.imshow(mat, cmap=cmap, norm=norm, aspect='auto')
    last_im = im
    ax.set_title(f'$d={d_model}$', pad=10)
    ax.set_xticks(range(len(head_order)))
    ax.set_xticklabels([str(h) for h in head_order])
    ax.set_yticks(range(len(layer_order)))
    ax.set_yticklabels([str(l) for l in layer_order])
    ax.set_xlabel('Heads')
    if ax is axes[0]:
        ax.set_ylabel('Layers')
    for i, L in enumerate(layer_order):
        for j, H in enumerate(head_order):
            val = mat[i][j]
            if pd.notna(val):
                text_color = 'white' if val >= 0.9 else 'black'
                ax.text(j, i, f'{val:.3f}', ha='center', va='center', fontsize=13, color=text_color)
    ax.set_xticks([x - 0.5 for x in range(1, len(head_order))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(layer_order))], minor=True)
    ax.grid(which='minor', color='white', linestyle='-', linewidth=1.6)
    ax.tick_params(which='minor', bottom=False, left=False)
fig.subplots_adjust(right=0.88)
cbar = fig.colorbar(last_im, ax=axes, fraction=0.022, pad=0.025)
cbar.set_label(metric_label, rotation=90, labelpad=14)
cbar.ax.tick_params(labelsize=12)
fig.savefig(pdf_path, bbox_inches='tight')
fig.savefig(png_path, bbox_inches='tight')
pass
pass
