"""Archived plotting reference; final revision PDFs are supplied in revision_r1/figures/.
Only paths and diagnostic messages were sanitized. No plot was executed for this release.
"""
from __future__ import annotations
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[2]
import argparse
from pathlib import Path
import warnings
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
CSV_PATH = str(REPO_ROOT / 'evidence/locked_sources/reproduction_inputs/head_original_schema.csv')
DEFAULT_OUT_DIR = Path(str(REPO_ROOT / 'outputs/revision_plotting/head_paper_figs'))
SIZE_TEST_OUT_DIR = Path(str(REPO_ROOT / 'outputs/revision_plotting/fig4_size_test'))
Y_LIMITS = (0.15, 1.06)
pool_order = ['mean', 'cls', 'attn', 'last']
family_order = ['Encoder-style', 'Decoder-style']
colors = {'Encoder-style': '#4C78A8', 'Decoder-style': '#F58518'}
metric_specs = [('test_f1_present_mean', '', 'Macro-F1'), ('pr_auc_present_mean', '//', 'PR-AUC')]

def load_data() -> pd.DataFrame:
    df = pd.read_csv(CSV_PATH)
    df['pool'] = pd.Categorical(df['pool'], categories=pool_order, ordered=True)
    df['family'] = pd.Categorical(df['family'], categories=family_order, ordered=True)
    return df.sort_values(['pool', 'family'])

def apply_rc(compact: bool, profile: dict[str, object] | None=None) -> None:
    if profile is not None:
        rc = {'font.size': profile.get('font_size', 7.0), 'axes.titlesize': profile.get('axis_label_fontsize', 7.0), 'axes.labelsize': profile.get('axis_label_fontsize', 7.0), 'xtick.labelsize': profile.get('tick_fontsize', 6.0), 'ytick.labelsize': profile.get('tick_fontsize', 6.0), 'legend.fontsize': profile.get('legend_fontsize', 6.0), 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 400}
    elif compact:
        rc = {'font.size': 6.8, 'axes.titlesize': 7.0, 'axes.labelsize': 7.0, 'xtick.labelsize': 6.4, 'ytick.labelsize': 6.4, 'legend.fontsize': 5.9, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 400}
    else:
        rc = {'font.size': 12, 'axes.titlesize': 13, 'axes.labelsize': 13, 'xtick.labelsize': 11, 'ytick.labelsize': 11, 'legend.fontsize': 11, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 300}
    plt.rcParams.update(rc)

def draw_figure(df: pd.DataFrame, figsize: tuple[float, float], compact: bool, profile: dict[str, object] | None=None):
    apply_rc(compact, profile)
    profile = profile or {}
    fig, ax = plt.subplots(figsize=figsize)
    group_x = list(range(len(pool_order)))
    bar_w = float(profile.get('bar_width', 0.145))
    value_fontsize = float(profile.get('annotation_fontsize', 5.2 if compact else 7.0))
    show_annotations = bool(profile.get('show_annotations', True))
    line_width = float(profile.get('line_width', 0.55 if compact else 0.9))
    label_dx = profile.get('label_dx') or {('Encoder-style', ''): -0.026, ('Encoder-style', '//'): 0.006, ('Decoder-style', ''): -0.006, ('Decoder-style', '//'): 0.026}
    label_dy = profile.get('label_dy') or {('Encoder-style', ''): 0.009, ('Encoder-style', '//'): 0.019, ('Decoder-style', ''): 0.009, ('Decoder-style', '//'): 0.019}
    per_label_offsets = profile.get('per_label_offsets') or {}
    for i, pool in enumerate(pool_order):
        sub = df[df['pool'] == pool].set_index('family')
        positions = {('Encoder-style', 'test_f1_present_mean'): i - 1.95 * bar_w, ('Encoder-style', 'pr_auc_present_mean'): i - 0.65 * bar_w, ('Decoder-style', 'test_f1_present_mean'): i + 0.65 * bar_w, ('Decoder-style', 'pr_auc_present_mean'): i + 1.95 * bar_w}
        for fam in family_order:
            for metric_col, hatch, _ in metric_specs:
                val = float(sub.loc[fam, metric_col])
                x = positions[fam, metric_col]
                ax.bar(x, val, width=bar_w, color=colors[fam], edgecolor='black', linewidth=line_width, hatch=hatch, zorder=3)
                if show_annotations:
                    metric_kind = 'pr_auc' if hatch == '//' else 'macro_f1'
                    dx_extra, dy_extra = per_label_offsets.get((pool, fam, metric_kind), (0.0, 0.0))
                    ax.text(x + label_dx[fam, hatch] + dx_extra, val + label_dy[fam, hatch] + dy_extra, f'{val:.3f}', ha='center', va='bottom', fontsize=value_fontsize, zorder=5)
    ax.set_xticks(group_x)
    ax.set_xticklabels(['Mean', 'CLS', 'Attn', 'Last'])
    ax.set_xlabel('Classification head', labelpad=float(profile.get('xlabel_pad', 1.0 if compact else 4.0)))
    ax.set_ylabel('Score', labelpad=float(profile.get('ylabel_pad', 1.0 if compact else 4.0)))
    ax.set_ylim(*Y_LIMITS)
    ax.grid(axis='y', alpha=0.22, linewidth=float(profile.get('grid_linewidth', 0.38 if compact else 0.6)))
    ax.tick_params(axis='both', pad=float(profile.get('tick_pad', 1.0 if compact else 3.5)), length=float(profile.get('tick_length', 2.0 if compact else 3.5)))
    ax.set_axisbelow(True)
    legend_handles = [Patch(facecolor=colors['Encoder-style'], edgecolor='black', linewidth=line_width, label='Encoder'), Patch(facecolor=colors['Decoder-style'], edgecolor='black', linewidth=line_width, label='Decoder'), Patch(facecolor='white', edgecolor='black', linewidth=line_width, label='Macro-F1'), Patch(facecolor='white', edgecolor='black', linewidth=line_width, hatch='//', label='PR-AUC')]
    ax.legend(handles=legend_handles, loc='upper center', bbox_to_anchor=(0.5, float(profile.get('legend_y', 1.18 if compact else 1.2))), ncol=4, frameon=False, handlelength=float(profile.get('legend_handlelength', 0.9 if compact else 1.8)), columnspacing=float(profile.get('legend_columnspacing', 0.45 if compact else 1.6)), handletextpad=float(profile.get('legend_handletextpad', 0.28 if compact else 0.8)), borderaxespad=0.0)
    rect = profile.get('tight_rect', [0, 0, 1, 0.9 if compact else 0.93])
    fig.tight_layout(rect=rect, pad=float(profile.get('tight_pad', 0.16 if compact else 1.08)))
    return (fig, ax)

def save_variant(df: pd.DataFrame, name: str, figsize: tuple[float, float], out_dir: Path, compact: bool, profile: dict[str, object] | None=None, pad_inches: float=0.02) -> dict[str, object]:
    pdf_path = out_dir / f'{name}.pdf'
    png_path = out_dir / f'{name}.png'
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fig, ax = draw_figure(df, figsize=figsize, compact=compact, profile=profile)
        fig.savefig(pdf_path, bbox_inches='tight', pad_inches=pad_inches)
        fig.savefig(png_path, bbox_inches='tight', pad_inches=pad_inches, dpi=400)
        y_limits = ax.get_ylim()
        plt.close(fig)
    return {'name': name, 'figsize': figsize, 'pdf_path': pdf_path, 'png_path': png_path, 'pdf_size': pdf_path.stat().st_size, 'png_size': png_path.stat().st_size, 'y_limits': y_limits, 'warnings': [str(w.message) for w in caught]}

def print_results(results: list[dict[str, object]]) -> None:
    pass
    for result in results:
        pass
        pass
        pass
        pass
        pass
        if result['warnings']:
            pass
            for warning in result['warnings']:
                pass
        else:
            pass

def run_size_test() -> None:
    SIZE_TEST_OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    variants = [('fig04_head_ablation_baseline_tight', (3.45, 1.75)), ('fig04_head_ablation_compact_h155', (3.45, 1.55)), ('fig04_head_ablation_compact_h140', (3.45, 1.4))]
    results = [save_variant(df, name, figsize, SIZE_TEST_OUT_DIR, compact=True) for name, figsize in variants]
    print_results(results)

def run_size_test_v2() -> None:
    out_dir = Path(str(REPO_ROOT / 'outputs/revision_plotting/fig4_size_test_v2'))
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_data()
    base_profile = {'font_size': 7.0, 'axis_label_fontsize': 7.0, 'tick_fontsize': 6.0, 'legend_fontsize': 6.0, 'annotation_fontsize': 5.7, 'line_width': 0.52, 'grid_linewidth': 0.35, 'legend_y': 1.16, 'legend_handlelength': 0.85, 'legend_columnspacing': 0.38, 'legend_handletextpad': 0.25, 'xlabel_pad': 0.5, 'ylabel_pad': 0.5, 'tick_pad': 0.7, 'tick_length': 1.8, 'tight_pad': 0.11, 'tight_rect': [0, 0, 1, 0.905], 'label_dy': {('Encoder-style', ''): 0.007, ('Encoder-style', '//'): 0.014, ('Decoder-style', ''): 0.007, ('Decoder-style', '//'): 0.014}}
    tighter_profile = {**base_profile, 'annotation_fontsize': 5.5, 'legend_y': 1.15, 'tight_rect': [0, 0, 1, 0.9]}
    staggered_profile = {**tighter_profile, 'annotation_fontsize': 5.2, 'label_dy': {('Encoder-style', ''): 0.006, ('Encoder-style', '//'): 0.011, ('Decoder-style', ''): 0.006, ('Decoder-style', '//'): 0.011}, 'per_label_offsets': {('mean', 'Encoder-style', 'pr_auc'): (0.01, -0.002), ('mean', 'Decoder-style', 'pr_auc'): (0.008, -0.002), ('cls', 'Encoder-style', 'pr_auc'): (0.01, -0.002), ('attn', 'Encoder-style', 'pr_auc'): (0.012, -0.003), ('attn', 'Decoder-style', 'pr_auc'): (0.01, -0.003), ('last', 'Encoder-style', 'pr_auc'): (0.01, -0.002), ('last', 'Decoder-style', 'pr_auc'): (0.01, -0.002)}}
    minimal_profile = {**tighter_profile, 'show_annotations': False, 'legend_y': 1.13, 'tight_rect': [0, 0, 1, 0.91]}
    variants = [('fig04_head_ablation_readable_h165', (3.35, 1.65), base_profile), ('fig04_head_ablation_readable_h155', (3.35, 1.55), tighter_profile), ('fig04_head_ablation_staggered_h155', (3.35, 1.55), staggered_profile), ('fig04_head_ablation_minimal_h150', (3.35, 1.5), minimal_profile)]
    results = [save_variant(df, name, figsize, out_dir, compact=True, profile=profile, pad_inches=0.02) for name, figsize, profile in variants]
    print_results(results)
    pass
FIG4_FIG5_TEST_OUT_DIR = Path(str(REPO_ROOT / 'outputs/revision_plotting/fig4_fig5_figsize_test'))

def _edge_report(path: Path) -> str:
    try:
        from PIL import Image
    except Exception:
        return 'not checked; Pillow unavailable'
    im = Image.open(path).convert('RGBA')
    bg = Image.new('RGBA', im.size, (255, 255, 255, 255))
    bg.alpha_composite(im)
    rgb = bg.convert('RGB')
    w, h = rgb.size
    bands = {'top': (0, 0, w, min(3, h)), 'bottom': (0, max(0, h - 3), w, h), 'left': (0, 0, min(3, w), h), 'right': (max(0, w - 3), 0, w, h)}
    flags = []
    for label, box in bands.items():
        crop = rgb.crop(box)
        nonwhite = sum((1 for r, g, b in crop.getdata() if min(r, g, b) < 245))
        if nonwhite:
            flags.append(f'{label}:{nonwhite}')
    return ', '.join(flags) if flags else 'none'

def save_variant_aliases(df: pd.DataFrame, name: str, aliases: list[str], figsize: tuple[float, float], out_dir: Path, compact: bool, profile: dict[str, object], pad_inches: float=0.02) -> dict[str, object]:
    paths = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fig, ax = draw_figure(df, figsize=figsize, compact=compact, profile=profile)
        for stem in [name] + aliases:
            pdf_path = out_dir / f'{stem}.pdf'
            png_path = out_dir / f'{stem}.png'
            fig.savefig(pdf_path, bbox_inches='tight', pad_inches=pad_inches)
            fig.savefig(png_path, bbox_inches='tight', pad_inches=pad_inches, dpi=400)
            paths.extend([pdf_path, png_path])
        result = {'name': name, 'aliases': aliases, 'figsize': figsize, 'x_limits': ax.get_xlim(), 'y_limits': ax.get_ylim(), 'x_scale': ax.get_xscale(), 'y_scale': ax.get_yscale(), 'warnings': [str(w.message) for w in caught], 'paths': paths, 'profile': profile}
        plt.close(fig)
    return result

def run_fig4_figsize_test() -> None:
    FIG4_FIG5_TEST_OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    base_profile = {'font_size': 6.7, 'axis_label_fontsize': 6.8, 'tick_fontsize': 5.8, 'legend_fontsize': 5.6, 'show_annotations': False, 'bar_width': 0.145, 'line_width': 0.44, 'grid_linewidth': 0.28, 'legend_y': 1.075, 'legend_handlelength': 0.72, 'legend_columnspacing': 0.28, 'legend_handletextpad': 0.2, 'xlabel_pad': 0.3, 'ylabel_pad': 0.4, 'tick_pad': 0.6, 'tick_length': 1.5, 'tight_pad': 0.04, 'tight_rect': [0, 0, 1, 0.895]}
    h125_profile = {**base_profile, 'legend_y': 1.068, 'tight_rect': [0, 0, 1, 0.89]}
    h115_profile = {**base_profile, 'legend_y': 1.055, 'tight_rect': [0, 0, 1, 0.88], 'tick_fontsize': 5.6, 'legend_fontsize': 5.4}
    variants = [('fig04_head_ablation_figsize_h135', ['fig_head_ablation_v4_figsize_h135'], (3.2, 1.35), base_profile), ('fig04_head_ablation_figsize_h125', ['fig_head_ablation_v4_figsize_h125'], (3.2, 1.25), h125_profile), ('fig04_head_ablation_figsize_h115_diagnostic', [], (3.2, 1.15), h115_profile)]
    results = [save_variant_aliases(df, name, aliases, figsize, FIG4_FIG5_TEST_OUT_DIR, True, profile, pad_inches=0.02) for name, aliases, figsize, profile in variants]
    pass
    pass
    pass
    for result in results:
        pass
        pass
        pass
        pass
        if result['warnings']:
            pass
            for warning in result['warnings']:
                pass
        else:
            pass
        for path in result['paths']:
            pass
            if path.suffix == '.png':
                pass
FIG4_FIG5_REFINED_OUT_DIR = Path(str(REPO_ROOT / 'outputs/revision_plotting/fig4_fig5_figsize_refined'))

def run_fig4_figsize_refined() -> None:
    FIG4_FIG5_REFINED_OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    base_profile = {'font_size': 6.6, 'axis_label_fontsize': 6.7, 'tick_fontsize': 5.7, 'legend_fontsize': 5.2, 'show_annotations': False, 'bar_width': 0.145, 'line_width': 0.42, 'grid_linewidth': 0.26, 'legend_y': 1.035, 'legend_handlelength': 0.78, 'legend_columnspacing': 0.5, 'legend_handletextpad': 0.26, 'xlabel_pad': 0.25, 'ylabel_pad': 0.35, 'tick_pad': 0.55, 'tick_length': 1.45, 'tight_pad': 0.025, 'tight_rect': [0, 0, 1, 0.855]}
    h125_profile = {**base_profile, 'legend_fontsize': 5.0, 'tick_fontsize': 5.6, 'legend_y': 1.03, 'legend_handlelength': 0.74, 'legend_columnspacing': 0.46, 'tight_rect': [0, 0, 1, 0.845]}
    variants = [('fig04_head_ablation_refined_h135', ['fig_head_ablation_v4_refined_h135'], (3.2, 1.35), base_profile), ('fig04_head_ablation_refined_h125', ['fig_head_ablation_v4_refined_h125'], (3.2, 1.25), h125_profile)]
    results = [save_variant_aliases(df, name, aliases, figsize, FIG4_FIG5_REFINED_OUT_DIR, True, profile, pad_inches=0.02) for name, aliases, figsize, profile in variants]
    pass
    pass
    for result in results:
        profile = result['profile'] if 'profile' in result else None
        pass
        pass
        pass
        pass
        pass
        pass
        if result['warnings']:
            pass
            for warning in result['warnings']:
                pass
        else:
            pass
        for path in result['paths']:
            pass
            if path.suffix == '.png':
                pass
FIG4_FIG5_FINAL_OUT_DIR = Path(str(REPO_ROOT / 'outputs/revision_plotting/fig4_fig5_final_tweak'))

def run_fig4_final_tweak() -> None:
    FIG4_FIG5_FINAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    profile = {'font_size': 6.6, 'axis_label_fontsize': 6.7, 'tick_fontsize': 5.7, 'legend_fontsize': 5.15, 'show_annotations': False, 'bar_width': 0.145, 'line_width': 0.42, 'grid_linewidth': 0.26, 'legend_y': 1.01, 'legend_handlelength': 0.78, 'legend_columnspacing': 0.5, 'legend_handletextpad': 0.26, 'xlabel_pad': 0.25, 'ylabel_pad': 0.35, 'tick_pad': 0.55, 'tick_length': 1.45, 'tight_pad': 0.02, 'tight_rect': [0, 0, 1, 0.84]}
    result = save_variant_aliases(df, 'fig04_head_ablation_final_h135', ['fig_head_ablation_v4_final_h135'], (3.2, 1.35), FIG4_FIG5_FINAL_OUT_DIR, True, profile, pad_inches=0.02)
    pass
    pass
    pass
    pass
    pass
    pass
    pass
    pass
    if result['warnings']:
        pass
        for warning in result['warnings']:
            pass
    else:
        pass
    for path in result['paths']:
        pass
        if path.suffix == '.png':
            pass

def run_default() -> None:
    DEFAULT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    result = save_variant(df, 'fig_head_ablation_v5', (6.8, 3.1), DEFAULT_OUT_DIR, compact=False)
    pass
    pass

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--size-test', action='store_true', help='write compact Fig. 4 size-test variants only')
    parser.add_argument('--size-test-v2', action='store_true', help='write compact Fig. 4 typography-scaled size-test variants only')
    parser.add_argument('--fig4-fig5-figsize-test', action='store_true', help='write archived Fig. 4 figsize variants only')
    parser.add_argument('--fig4-fig5-refined', action='store_true', help='write refined compact Fig. 4 variants only')
    parser.add_argument('--fig4-fig5-final-tweak', action='store_true', help='write final compact Fig. 4 tweak only')
    args = parser.parse_args()
    if args.fig4_fig5_final_tweak:
        run_fig4_final_tweak()
    elif args.fig4_fig5_refined:
        run_fig4_figsize_refined()
    elif args.fig4_fig5_figsize_test:
        run_fig4_figsize_test()
    elif args.size_test_v2:
        run_size_test_v2()
    elif args.size_test:
        run_size_test()
    else:
        run_default()
if __name__ == '__main__':
    main()
