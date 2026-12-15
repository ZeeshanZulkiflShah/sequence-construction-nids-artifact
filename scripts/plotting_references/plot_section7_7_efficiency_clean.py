"""Archived plotting reference; final revision PDFs are supplied in revision_r1/figures/.
Only paths and diagnostic messages were sanitized. No plot was executed for this release.
"""
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[2]
import argparse
from pathlib import Path
import sys
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 12, 'axes.labelsize': 13, 'xtick.labelsize': 11, 'ytick.labelsize': 11, 'legend.fontsize': 11, 'pdf.fonttype': 42, 'ps.fonttype': 42})
base = str(REPO_ROOT / 'evidence/locked_sources/reproduction_inputs')
shallow = pd.read_csv(f'{base}/section7_7_shallow_context_manifest.csv')
llm = pd.read_csv(f'{base}/section7_7_llm_context_manifest.csv')
shallow['macro_f1'] = shallow['quality_metric']
llm['macro_f1'] = llm['quality_metric']
shallow = shallow.sort_values('max_len_or_tokens')
llm = llm.sort_values('max_len_or_tokens')

def _format_axis_limits(ax):
    return {'xlim': tuple((float(v) for v in ax.get_xlim())), 'ylim': tuple((float(v) for v in ax.get_ylim())), 'xscale': ax.get_xscale(), 'yscale': ax.get_yscale()}

def _apply_context_tradeoff_rc(profile):
    plt.rcParams.update({'font.size': profile['font_size'], 'axes.labelsize': profile['axis_label_fontsize'], 'xtick.labelsize': profile['tick_fontsize'], 'ytick.labelsize': profile['tick_fontsize'], 'legend.fontsize': profile['legend_fontsize'], 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 400})

def _plot_context_tradeoff_variant(figsize, profile):
    _apply_context_tradeoff_rc(profile)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, gridspec_kw={'height_ratios': [2, 1]}, sharex=False)
    line_width = profile['line_width']
    marker_size = profile['marker_size']
    marker_edge_width = profile['marker_edge_width']
    grid_width = profile['grid_linewidth']
    ax1.plot(shallow['max_len_or_tokens'], shallow['test_acc'], marker='o', linewidth=line_width, markersize=marker_size, color='#4C78A8', markeredgecolor='black', markeredgewidth=marker_edge_width, label='Shallow Accuracy')
    ax1.plot(shallow['max_len_or_tokens'], shallow['macro_f1'], marker='o', linestyle='--', linewidth=line_width, markersize=marker_size, color='#F58518', markeredgecolor='black', markeredgewidth=marker_edge_width, label='Shallow Macro-F1')
    ax1.plot(llm['max_len_or_tokens'], llm['test_acc'], marker='s', linewidth=line_width, markersize=marker_size, color='#54A24B', markeredgecolor='black', markeredgewidth=marker_edge_width, label='ModernBERT Accuracy')
    ax1.plot(llm['max_len_or_tokens'], llm['macro_f1'], marker='s', linestyle='--', linewidth=line_width, markersize=marker_size, color='#E45756', markeredgecolor='black', markeredgewidth=marker_edge_width, label='ModernBERT Macro-F1')
    ax1.set_ylabel('Detection Score', labelpad=profile['ylabel_pad'])
    ax1.set_ylim(0.55, 1.0)
    ax1.grid(alpha=0.3, linestyle=':', linewidth=grid_width)
    ax1.set_axisbelow(True)
    ax1.legend(ncol=2, loc='lower right', frameon=True, fontsize=profile['legend_fontsize'], handlelength=profile['legend_handlelength'], columnspacing=profile['legend_columnspacing'], handletextpad=profile['legend_handletextpad'], borderpad=profile['legend_borderpad'], labelspacing=profile['legend_labelspacing'])
    ax2.plot(shallow['max_len_or_tokens'], shallow['infer_windows_per_sec_bench'], marker='o', linewidth=line_width, markersize=marker_size, color='#4C78A8', markeredgecolor='black', markeredgewidth=marker_edge_width, label='Shallow Transformer')
    ax2.plot(llm['max_len_or_tokens'], llm['infer_windows_per_sec_bench'], marker='s', linewidth=line_width, markersize=marker_size, color='#E45756', markeredgecolor='black', markeredgewidth=marker_edge_width, label='ModernBERT')
    ax2.set_yscale('log')
    ax2.set_xlabel('Context Length / Token Budget', labelpad=profile['xlabel_pad'])
    ax2.set_ylabel(profile.get('throughput_ylabel', 'Throughput\n(windows/s)'), labelpad=profile['ylabel_pad'])
    ax2.grid(alpha=0.3, linestyle=':', linewidth=grid_width)
    ax2.set_axisbelow(True)
    ax2.legend(loc='upper right', frameon=True, fontsize=profile['legend_fontsize'], handlelength=profile['legend_handlelength'], borderpad=profile['legend_borderpad'], labelspacing=profile['legend_labelspacing'])
    for ax in (ax1, ax2):
        ax.tick_params(axis='both', pad=profile['tick_pad'], length=profile['tick_length'], width=profile['tick_width'])
    fig.subplots_adjust(left=profile['left'], right=profile['right'], top=profile['top'], bottom=profile['bottom'], hspace=profile['hspace'])
    return (fig, ax1, ax2)

def _save_context_tradeoff_variant(name, aliases, figsize, profile, out_dir):
    result = {'name': name, 'aliases': aliases, 'figsize': figsize, 'profile': profile}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fig, ax1, ax2 = _plot_context_tradeoff_variant(figsize, profile)
        paths = []
        for stem in [name] + aliases:
            pdf_path = out_dir / f'{stem}.pdf'
            png_path = out_dir / f'{stem}.png'
            fig.savefig(pdf_path, bbox_inches='tight', pad_inches=profile['pad_inches'], dpi=300)
            fig.savefig(png_path, bbox_inches='tight', pad_inches=profile['pad_inches'], dpi=400)
            paths.extend([pdf_path, png_path])
        result.update({'top_limits': _format_axis_limits(ax1), 'bottom_limits': _format_axis_limits(ax2), 'warnings': [str(w.message) for w in caught], 'paths': paths})
        plt.close(fig)
    return result

def _edge_report(path):
    try:
        from PIL import Image
    except Exception:
        return 'not checked; Pillow unavailable'
    im = Image.open(path).convert('RGBA')
    bg = Image.new('RGBA', im.size, (255, 255, 255, 255))
    bg.alpha_composite(im)
    rgb = bg.convert('RGB')
    w, h = rgb.size
    bands = {'top': (0, 0, w, min(4, h)), 'bottom': (0, max(0, h - 4), w, h), 'left': (0, 0, min(4, w), h), 'right': (max(0, w - 4), 0, w, h)}
    flags = []
    for label, box in bands.items():
        crop = rgb.crop(box)
        nonwhite = sum((1 for r, g, b in crop.getdata() if min(r, g, b) < 245))
        if nonwhite:
            flags.append(f'{label}:{nonwhite}')
    return ', '.join(flags) if flags else 'none'

def run_context_tradeoff_size_test():
    out_dir = Path(str(REPO_ROOT / 'outputs/revision_plotting/fig6_size_test'))
    out_dir.mkdir(parents=True, exist_ok=True)
    baseline_profile = {'font_size': 12, 'axis_label_fontsize': 13, 'tick_fontsize': 11, 'legend_fontsize': 11, 'line_width': 2.0, 'marker_size': 6.0, 'marker_edge_width': 1.2, 'grid_linewidth': 0.5, 'legend_handlelength': 2.0, 'legend_columnspacing': 1.0, 'legend_handletextpad': 0.8, 'legend_borderpad': 0.4, 'legend_labelspacing': 0.5, 'xlabel_pad': 4.0, 'ylabel_pad': 4.0, 'tick_pad': 3.5, 'tick_length': 3.5, 'tick_width': 0.8, 'left': 0.14, 'right': 0.98, 'top': 0.98, 'bottom': 0.1, 'hspace': 0.22, 'pad_inches': 0.02}
    compact_profile = {'font_size': 7.0, 'axis_label_fontsize': 7.0, 'tick_fontsize': 6.0, 'legend_fontsize': 5.8, 'line_width': 1.15, 'marker_size': 3.2, 'marker_edge_width': 0.55, 'grid_linewidth': 0.32, 'legend_handlelength': 1.15, 'legend_columnspacing': 0.55, 'legend_handletextpad': 0.35, 'legend_borderpad': 0.24, 'legend_labelspacing': 0.22, 'xlabel_pad': 1.0, 'ylabel_pad': 1.0, 'tick_pad': 1.0, 'tick_length': 2.0, 'tick_width': 0.55, 'left': 0.17, 'right': 0.985, 'top': 0.985, 'bottom': 0.16, 'hspace': 0.13, 'pad_inches': 0.02}
    more_compact_profile = {**compact_profile, 'font_size': 6.7, 'axis_label_fontsize': 6.7, 'tick_fontsize': 5.8, 'legend_fontsize': 5.5, 'line_width': 1.05, 'marker_size': 3.0, 'left': 0.175, 'bottom': 0.165, 'hspace': 0.1}
    diagnostic_profile = {**more_compact_profile, 'font_size': 6.3, 'axis_label_fontsize': 6.5, 'tick_fontsize': 5.5, 'legend_fontsize': 5.2, 'line_width': 1.0, 'marker_size': 2.7, 'legend_handlelength': 1.0, 'legend_columnspacing': 0.42, 'legend_labelspacing': 0.16, 'left': 0.18, 'bottom': 0.17, 'hspace': 0.08}
    variants = [('fig06_context_tradeoff_baseline_tight', ['fig_context_tradeoff_baseline_tight'], (7.7, 5.7), baseline_profile), ('fig06_context_tradeoff_compact_h205', ['fig_context_tradeoff_compact_h205'], (3.35, 2.05), compact_profile), ('fig06_context_tradeoff_compact_h190', ['fig_context_tradeoff_compact_h190'], (3.35, 1.9), more_compact_profile), ('fig06_context_tradeoff_compact_h175_diagnostic', [], (3.35, 1.75), diagnostic_profile)]
    results = [_save_context_tradeoff_variant(*variant, out_dir) for variant in variants]
    pass
    for result in results:
        profile = result['profile']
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

def _plot_context_tradeoff_refined_variant(figsize, profile):
    _apply_context_tradeoff_rc(profile)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, gridspec_kw={'height_ratios': [2, 1]}, sharex=True)
    line_width = profile['line_width']
    marker_size = profile['marker_size']
    marker_edge_width = profile['marker_edge_width']
    grid_width = profile['grid_linewidth']
    ax1.plot(shallow['max_len_or_tokens'], shallow['test_acc'], marker='o', linewidth=line_width, markersize=marker_size, color='#4C78A8', markeredgecolor='black', markeredgewidth=marker_edge_width, label='Shallow Accuracy')
    ax1.plot(shallow['max_len_or_tokens'], shallow['macro_f1'], marker='o', linestyle='--', linewidth=line_width, markersize=marker_size, color='#F58518', markeredgecolor='black', markeredgewidth=marker_edge_width, label='Shallow Macro-F1')
    ax1.plot(llm['max_len_or_tokens'], llm['test_acc'], marker='s', linewidth=line_width, markersize=marker_size, color='#54A24B', markeredgecolor='black', markeredgewidth=marker_edge_width, label='ModernBERT Accuracy')
    ax1.plot(llm['max_len_or_tokens'], llm['macro_f1'], marker='s', linestyle='--', linewidth=line_width, markersize=marker_size, color='#E45756', markeredgecolor='black', markeredgewidth=marker_edge_width, label='ModernBERT Macro-F1')
    ax1.set_ylabel('Detection Score', labelpad=profile['ylabel_pad'])
    ax1.set_ylim(0.55, 1.0)
    ax1.grid(alpha=0.3, linestyle=':', linewidth=grid_width)
    ax1.set_axisbelow(True)
    ax1.tick_params(labelbottom=False)
    ax1.set_xlabel('')
    ax1.legend(ncol=2, loc='lower right', frameon=True, fontsize=profile['legend_fontsize'], handlelength=profile['legend_handlelength'], columnspacing=profile['legend_columnspacing'], handletextpad=profile['legend_handletextpad'], borderpad=profile['legend_borderpad'], labelspacing=profile['legend_labelspacing'])
    ax2.plot(shallow['max_len_or_tokens'], shallow['infer_windows_per_sec_bench'], marker='o', linewidth=line_width, markersize=marker_size, color='#4C78A8', markeredgecolor='black', markeredgewidth=marker_edge_width, label='Shallow Transformer')
    ax2.plot(llm['max_len_or_tokens'], llm['infer_windows_per_sec_bench'], marker='s', linewidth=line_width, markersize=marker_size, color='#E45756', markeredgecolor='black', markeredgewidth=marker_edge_width, label='ModernBERT')
    ax2.set_yscale('log')
    ax2.set_xlabel('Context Length / Token Budget', labelpad=profile['xlabel_pad'])
    ax2.set_ylabel(profile.get('throughput_ylabel', 'Throughput\n(windows/s)'), labelpad=profile['ylabel_pad'])
    ax2.grid(alpha=0.3, linestyle=':', linewidth=grid_width)
    ax2.set_axisbelow(True)
    ax2.legend(loc='upper right', frameon=True, fontsize=profile['legend_fontsize'], handlelength=profile['legend_handlelength'], borderpad=profile['legend_borderpad'], labelspacing=profile['legend_labelspacing'])
    for ax in (ax1, ax2):
        ax.tick_params(axis='both', pad=profile['tick_pad'], length=profile['tick_length'], width=profile['tick_width'])
    fig.subplots_adjust(left=profile['left'], right=profile['right'], top=profile['top'], bottom=profile['bottom'], hspace=profile['hspace'])
    return (fig, ax1, ax2)

def _save_context_tradeoff_refined_variant(name, aliases, figsize, profile, out_dir):
    result = {'name': name, 'aliases': aliases, 'figsize': figsize, 'profile': profile}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fig, ax1, ax2 = _plot_context_tradeoff_refined_variant(figsize, profile)
        paths = []
        for stem in [name] + aliases:
            pdf_path = out_dir / f'{stem}.pdf'
            png_path = out_dir / f'{stem}.png'
            fig.savefig(pdf_path, bbox_inches='tight', pad_inches=profile['pad_inches'], dpi=300)
            fig.savefig(png_path, bbox_inches='tight', pad_inches=profile['pad_inches'], dpi=400)
            paths.extend([pdf_path, png_path])
        fig.canvas.draw()
        top_tick_labels_visible = [label.get_visible() for label in ax1.get_xticklabels()]
        result.update({'top_limits': _format_axis_limits(ax1), 'bottom_limits': _format_axis_limits(ax2), 'top_x_tick_labels_visible': top_tick_labels_visible, 'warnings': [str(w.message) for w in caught], 'paths': paths})
        plt.close(fig)
    return result

def run_context_tradeoff_size_test_v2():
    out_dir = Path(str(REPO_ROOT / 'outputs/revision_plotting/fig6_size_test_v2'))
    out_dir.mkdir(parents=True, exist_ok=True)
    refined_profile = {'font_size': 7.0, 'axis_label_fontsize': 7.0, 'tick_fontsize': 6.0, 'legend_fontsize': 5.8, 'line_width': 1.15, 'marker_size': 3.2, 'marker_edge_width': 0.55, 'grid_linewidth': 0.32, 'legend_handlelength': 1.15, 'legend_columnspacing': 0.55, 'legend_handletextpad': 0.35, 'legend_borderpad': 0.24, 'legend_labelspacing': 0.22, 'xlabel_pad': 1.0, 'ylabel_pad': 1.0, 'tick_pad': 1.0, 'tick_length': 2.0, 'tick_width': 0.55, 'left': 0.17, 'right': 0.985, 'top': 0.985, 'bottom': 0.16, 'hspace': 0.08, 'pad_inches': 0.02}
    refined_h200_profile = {**refined_profile, 'hspace': 0.075, 'bottom': 0.165}
    variants = [('fig06_context_tradeoff_refined_h205', ['fig_context_tradeoff_refined_h205'], (3.35, 2.05), refined_profile), ('fig06_context_tradeoff_refined_h200', ['fig_context_tradeoff_refined_h200'], (3.35, 2.0), refined_h200_profile)]
    results = [_save_context_tradeoff_refined_variant(*variant, out_dir) for variant in variants]
    pass
    for result in results:
        profile = result['profile']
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
PARETO_LLM_PLACEMENTS = [(64, 450, 0.018), (128, -450, -0.017), (256, 1400, -0.0017), (512, -1200, -0.015), (1024, 600, 0.017), (1536, -900, -0.0145), (2048, 550, 0.018), (4096, -250, -0.011)]
PARETO_SHALLOW_PLACEMENTS = [(128, 2000, 0.031), (256, -2200, 0.024), (384, 2400, -0.0185), (512, -2600, 0.031), (768, 2200, 0.023), (1024, -2400, -0.0205)]

def _add_pareto_label(ax, x, y, label, x_offset, y_offset, color, profile):
    label_x = x + x_offset
    label_y = y + y_offset
    ax.annotate('', xy=(x, y), xytext=(label_x, label_y), arrowprops=dict(arrowstyle='-', color=color, linewidth=profile['connector_width'], alpha=0.55, linestyle='--'), zorder=1)
    ax.text(label_x, label_y, label, fontsize=profile['point_label_fontsize'], fontweight='bold', ha='center', va='center', bbox=dict(boxstyle=f"round,pad={profile['label_pad']}", facecolor='white', edgecolor='none', alpha=0.72), zorder=4)

def _apply_pareto_rc(profile):
    plt.rcParams.update({'font.size': profile['font_size'], 'axes.labelsize': profile['axis_label_fontsize'], 'xtick.labelsize': profile['tick_fontsize'], 'ytick.labelsize': profile['tick_fontsize'], 'legend.fontsize': profile['legend_fontsize'], 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 400})

def _plot_pareto_variant(figsize, profile):
    _apply_pareto_rc(profile)
    fig, ax = plt.subplots(figsize=figsize)
    ax.scatter(shallow['infer_windows_per_sec_bench'], shallow['macro_f1'], s=profile['marker_area'], edgecolor='black', linewidth=profile['marker_edge_width'], color='#4C78A8', label='Shallow Transformer', zorder=3)
    ax.scatter(llm['infer_windows_per_sec_bench'], llm['macro_f1'], s=profile['marker_area'], marker='s', edgecolor='black', linewidth=profile['marker_edge_width'], color='#E45756', label='ModernBERT', zorder=3)
    ax.plot(shallow['infer_windows_per_sec_bench'], shallow['macro_f1'], color='#4C78A8', linewidth=profile['line_width'], zorder=1)
    ax.plot(llm['infer_windows_per_sec_bench'], llm['macro_f1'], color='#E45756', linewidth=profile['line_width'], zorder=1)
    ax.set_xscale('log')
    llm_dict = {tok: (x_off, y_off) for tok, x_off, y_off in PARETO_LLM_PLACEMENTS}
    shallow_dict = {tok: (x_off, y_off) for tok, x_off, y_off in PARETO_SHALLOW_PLACEMENTS}
    for _, r in llm.iterrows():
        tok = int(r['max_len_or_tokens'])
        x_offset, y_offset = llm_dict.get(tok, (200, 0.008))
        _add_pareto_label(ax, r['infer_windows_per_sec_bench'], r['macro_f1'], f'{tok}', x_offset, y_offset, '#E45756', profile)
    for _, r in shallow.iterrows():
        tok = int(r['max_len_or_tokens'])
        x_offset, y_offset = shallow_dict.get(tok, (500, 0.008))
        _add_pareto_label(ax, r['infer_windows_per_sec_bench'], r['macro_f1'], f'{tok}', x_offset, y_offset, '#4C78A8', profile)
    ax.set_xlabel(profile.get('throughput_xlabel', 'Throughput (windows/s)'), labelpad=profile['xlabel_pad'])
    ax.set_ylabel('Macro-F1 (↑ better)', labelpad=profile['ylabel_pad'])
    ax.grid(alpha=0.3, linestyle=':', linewidth=profile['grid_linewidth'])
    ax.set_axisbelow(True)
    ax.legend(loc='lower right', frameon=True, fontsize=profile['legend_fontsize'], handlelength=profile['legend_handlelength'], borderpad=profile['legend_borderpad'], labelspacing=profile['legend_labelspacing'], handletextpad=profile['legend_handletextpad'])
    ax.margins(x=0.15, y=0.12)
    ax.tick_params(axis='both', pad=profile['tick_pad'], length=profile['tick_length'], width=profile['tick_width'])
    fig.subplots_adjust(left=profile['left'], right=profile['right'], top=profile['top'], bottom=profile['bottom'])
    return (fig, ax)

def _save_pareto_variant(name, aliases, figsize, profile, out_dir):
    result = {'name': name, 'aliases': aliases, 'figsize': figsize, 'profile': profile}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fig, ax = _plot_pareto_variant(figsize, profile)
        paths = []
        for stem in [name] + aliases:
            pdf_path = out_dir / f'{stem}.pdf'
            png_path = out_dir / f'{stem}.png'
            fig.savefig(pdf_path, bbox_inches='tight', pad_inches=profile['pad_inches'], dpi=300)
            fig.savefig(png_path, bbox_inches='tight', pad_inches=profile['pad_inches'], dpi=400)
            paths.extend([pdf_path, png_path])
        result.update({'limits': _format_axis_limits(ax), 'warnings': [str(w.message) for w in caught], 'paths': paths})
        plt.close(fig)
    return result

def run_pareto_size_test():
    out_dir = Path(str(REPO_ROOT / 'outputs/revision_plotting/fig7_size_test'))
    out_dir.mkdir(parents=True, exist_ok=True)
    baseline_profile = {'font_size': 12, 'axis_label_fontsize': 13, 'tick_fontsize': 11, 'legend_fontsize': 11, 'point_label_fontsize': 9.0, 'line_width': 1.5, 'connector_width': 1.2, 'marker_area': 110, 'marker_edge_width': 1.0, 'grid_linewidth': 0.5, 'label_pad': 0.35, 'legend_handlelength': 2.0, 'legend_borderpad': 0.4, 'legend_labelspacing': 0.5, 'legend_handletextpad': 0.8, 'xlabel_pad': 4.0, 'ylabel_pad': 4.0, 'tick_pad': 3.5, 'tick_length': 3.5, 'tick_width': 0.8, 'left': 0.12, 'right': 0.96, 'top': 0.96, 'bottom': 0.13, 'pad_inches': 0.02}
    compact_profile = {'font_size': 7.0, 'axis_label_fontsize': 7.0, 'tick_fontsize': 6.0, 'legend_fontsize': 5.8, 'point_label_fontsize': 5.5, 'line_width': 0.95, 'connector_width': 0.55, 'marker_area': 27, 'marker_edge_width': 0.45, 'grid_linewidth': 0.3, 'label_pad': 0.16, 'legend_handlelength': 1.05, 'legend_borderpad': 0.22, 'legend_labelspacing': 0.18, 'legend_handletextpad': 0.3, 'xlabel_pad': 1.0, 'ylabel_pad': 1.0, 'tick_pad': 1.0, 'tick_length': 2.0, 'tick_width': 0.55, 'left': 0.18, 'right': 0.975, 'top': 0.96, 'bottom': 0.2, 'pad_inches': 0.02}
    more_compact_profile = {**compact_profile, 'font_size': 6.7, 'axis_label_fontsize': 6.7, 'tick_fontsize': 5.8, 'legend_fontsize': 5.5, 'point_label_fontsize': 4.8, 'line_width': 0.85, 'connector_width': 0.48, 'marker_area': 23, 'label_pad': 0.13, 'bottom': 0.22}
    diagnostic_profile = {**more_compact_profile, 'font_size': 6.3, 'axis_label_fontsize': 6.3, 'tick_fontsize': 5.4, 'legend_fontsize': 5.2, 'point_label_fontsize': 4.6, 'line_width': 0.8, 'connector_width': 0.42, 'marker_area': 20, 'label_pad': 0.11, 'bottom': 0.24}
    variants = [('fig07_efficiency_frontier_baseline_tight', ['fig_pareto_tradeoff_baseline_tight'], (8.5, 5.2), baseline_profile), ('fig07_efficiency_frontier_compact_h155', ['fig_pareto_tradeoff_compact_h155'], (3.2, 1.55), compact_profile), ('fig07_efficiency_frontier_compact_h140', ['fig_pareto_tradeoff_compact_h140'], (3.2, 1.4), more_compact_profile), ('fig07_efficiency_frontier_compact_h125_diagnostic', [], (3.2, 1.25), diagnostic_profile)]
    results = [_save_pareto_variant(*variant, out_dir) for variant in variants]
    pass
    pass
    pass
    for result in results:
        profile = result['profile']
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
PARETO_FIXED_XLIM = (192.4479070684947, 4208231.60876532)
PARETO_FIXED_YLIM = (0.5446999378809032, 0.9958914269298723)
HALO_SHALLOW_OFFSETS = {128: (8, 8), 256: (0, 9), 384: (0, -9), 512: (0, 9), 768: (-8, 8), 1024: (-8, -9)}
HALO_LLM_OFFSETS = {4096: (-10, 0), 2048: (0, 9), 1536: (-10, 0), 1024: (10, 0), 512: (-8, -8), 256: (8, -8), 128: (0, -9), 64: (8, 8)}

def _halo_path_effects(profile):
    import matplotlib.patheffects as pe
    return [pe.Stroke(linewidth=profile['halo_width'], foreground='white'), pe.Normal()]

def _add_halo_label(ax, x, y, label, xytext, profile, leader=False):
    arrowprops = None
    if leader:
        arrowprops = dict(arrowstyle='-', color='#B8B8B8', linewidth=profile['leader_width'], alpha=0.85, shrinkA=0, shrinkB=profile['leader_shrink_b'], zorder=profile.get('leader_zorder', 4))
    ax.annotate(label, xy=(x, y), xytext=xytext, textcoords='offset points', ha='center', va='center', fontsize=profile['point_label_fontsize'], fontweight=profile['point_label_weight'], color='black', path_effects=_halo_path_effects(profile), arrowprops=arrowprops, zorder=5)

def _plot_pareto_halo_variant(figsize, profile):
    _apply_pareto_rc(profile)
    fig, ax = plt.subplots(figsize=figsize)
    ax.scatter(shallow['infer_windows_per_sec_bench'], shallow['macro_f1'], s=profile['marker_area'], edgecolor='black', linewidth=profile['marker_edge_width'], color='#4C78A8', label='Shallow Transformer', zorder=3)
    ax.scatter(llm['infer_windows_per_sec_bench'], llm['macro_f1'], s=profile['marker_area'], marker='s', edgecolor='black', linewidth=profile['marker_edge_width'], color='#E45756', label='ModernBERT', zorder=3)
    ax.plot(shallow['infer_windows_per_sec_bench'], shallow['macro_f1'], color='#4C78A8', linewidth=profile['line_width'], zorder=1)
    ax.plot(llm['infer_windows_per_sec_bench'], llm['macro_f1'], color='#E45756', linewidth=profile['line_width'], zorder=1)
    ax.set_xscale('log')
    ax.set_xlim(*PARETO_FIXED_XLIM)
    ax.set_ylim(*PARETO_FIXED_YLIM)
    shallow_offsets = profile.get('shallow_offsets', HALO_SHALLOW_OFFSETS)
    llm_offsets = profile.get('llm_offsets', HALO_LLM_OFFSETS)
    leader_labels = profile['leader_labels']
    for _, r in llm.iterrows():
        tok = int(r['max_len_or_tokens'])
        _add_halo_label(ax, r['infer_windows_per_sec_bench'], r['macro_f1'], f'{tok}', llm_offsets[tok], profile, leader=('llm', tok) in leader_labels)
    for _, r in shallow.iterrows():
        tok = int(r['max_len_or_tokens'])
        _add_halo_label(ax, r['infer_windows_per_sec_bench'], r['macro_f1'], f'{tok}', shallow_offsets[tok], profile, leader=('shallow', tok) in leader_labels)
    ax.set_xlabel(profile.get('throughput_xlabel', 'Throughput (windows/s)'), labelpad=profile['xlabel_pad'])
    ax.set_ylabel('Macro-F1 (↑ better)', labelpad=profile['ylabel_pad'])
    ax.grid(alpha=0.3, linestyle=':', linewidth=profile['grid_linewidth'])
    ax.set_axisbelow(True)
    ax.legend(loc='lower right', frameon=True, fontsize=profile['legend_fontsize'], handlelength=profile['legend_handlelength'], borderpad=profile['legend_borderpad'], labelspacing=profile['legend_labelspacing'], handletextpad=profile['legend_handletextpad'])
    ax.tick_params(axis='both', pad=profile['tick_pad'], length=profile['tick_length'], width=profile['tick_width'])
    fig.subplots_adjust(left=profile['left'], right=profile['right'], top=profile['top'], bottom=profile['bottom'])
    return (fig, ax)

def _save_pareto_halo_variant(name, aliases, figsize, profile, out_dir):
    result = {'name': name, 'aliases': aliases, 'figsize': figsize, 'profile': profile}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fig, ax = _plot_pareto_halo_variant(figsize, profile)
        paths = []
        for stem in [name] + aliases:
            pdf_path = out_dir / f'{stem}.pdf'
            png_path = out_dir / f'{stem}.png'
            fig.savefig(pdf_path, bbox_inches='tight', pad_inches=profile['pad_inches'], dpi=300)
            fig.savefig(png_path, bbox_inches='tight', pad_inches=profile['pad_inches'], dpi=400)
            paths.extend([pdf_path, png_path])
        result.update({'limits': _format_axis_limits(ax), 'warnings': [str(w.message) for w in caught], 'paths': paths})
        plt.close(fig)
    return result

def run_pareto_halo_test():
    out_dir = Path(str(REPO_ROOT / 'outputs/revision_plotting/fig7_halo_test'))
    out_dir.mkdir(parents=True, exist_ok=True)
    base_profile = {'font_size': 7.0, 'axis_label_fontsize': 7.0, 'tick_fontsize': 6.0, 'legend_fontsize': 5.8, 'point_label_fontsize': 5.8, 'point_label_weight': 'semibold', 'halo_width': 1.1, 'leader_width': 0.35, 'leader_shrink_b': 2.2, 'line_width': 0.9, 'marker_area': 24, 'marker_edge_width': 0.42, 'grid_linewidth': 0.3, 'legend_handlelength': 1.05, 'legend_borderpad': 0.22, 'legend_labelspacing': 0.18, 'legend_handletextpad': 0.3, 'xlabel_pad': 1.0, 'ylabel_pad': 1.0, 'tick_pad': 1.0, 'tick_length': 2.0, 'tick_width': 0.55, 'left': 0.18, 'right': 0.975, 'top': 0.96, 'bottom': 0.2, 'pad_inches': 0.02, 'leader_labels': {('llm', 4096), ('llm', 1536), ('llm', 1024), ('llm', 512), ('shallow', 768), ('shallow', 1024)}}
    more_leaders_profile = {**base_profile, 'leader_labels': {('llm', 4096), ('llm', 2048), ('llm', 1536), ('llm', 1024), ('llm', 512), ('llm', 256), ('llm', 128), ('llm', 64), ('shallow', 128), ('shallow', 384), ('shallow', 768), ('shallow', 1024)}}
    clean_alt_profile = {**base_profile, 'point_label_fontsize': 5.6, 'halo_width': 1.2, 'marker_area': 22, 'line_width': 0.85, 'leader_labels': {('llm', 4096), ('llm', 1536), ('llm', 512), ('shallow', 768), ('shallow', 1024)}, 'llm_offsets': {**HALO_LLM_OFFSETS, 4096: (-12, 0), 2048: (0, 8), 1536: (-12, 0), 1024: (11, 0), 512: (-9, -8), 256: (9, -8)}, 'shallow_offsets': {**HALO_SHALLOW_OFFSETS, 128: (8, 7), 256: (0, 8), 512: (0, 8), 768: (-9, 8), 1024: (-9, -8)}}
    variants = [('fig07_efficiency_frontier_halo_min_leaders_h155', ['fig_pareto_tradeoff_halo_min_leaders_h155'], (3.2, 1.55), base_profile), ('fig07_efficiency_frontier_halo_more_leaders_h155', ['fig_pareto_tradeoff_halo_more_leaders_h155'], (3.2, 1.55), more_leaders_profile), ('fig07_efficiency_frontier_halo_clean_alt_h155', ['fig_pareto_tradeoff_halo_clean_alt_h155'], (3.2, 1.55), clean_alt_profile)]
    results = [_save_pareto_halo_variant(*variant, out_dir) for variant in variants]
    pass
    pass
    pass
    for result in results:
        profile = result['profile']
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
SELECTED_SHALLOW_LABELS = {128, 512, 1024}
SELECTED_LLM_LABELS = {64, 512, 1024, 4096}
SELECTED_SHALLOW_OFFSETS = {128: (8, 6), 512: (-8, 6), 1024: (-8, -8)}
SELECTED_LLM_OFFSETS = {64: (8, 6), 512: (-8, -7), 1024: (9, 0), 4096: (-10, 0)}

def _selected_label_path_effects(use_halo):
    if not use_halo:
        return None
    import matplotlib.patheffects as pe
    return [pe.withStroke(linewidth=1.0, foreground='white')]

def _add_selected_label(ax, x, y, label, xytext, profile, use_halo=False, leader=False):
    arrowprops = None
    if leader:
        arrowprops = dict(arrowstyle='-', color='#B8B8B8', linewidth=0.35, alpha=0.55, shrinkA=0, shrinkB=2.0)
    ax.annotate(label, xy=(x, y), xytext=xytext, textcoords='offset points', ha='center', va='center', fontsize=profile['point_label_fontsize'], fontweight=profile['point_label_weight'], color='black', path_effects=_selected_label_path_effects(use_halo), arrowprops=arrowprops, zorder=5)

def _plot_pareto_selected_label_variant(figsize, profile, use_halo=False, show_labels=True, leader_labels=None):
    _apply_pareto_rc(profile)
    fig, ax = plt.subplots(figsize=figsize)
    ax.scatter(shallow['infer_windows_per_sec_bench'], shallow['macro_f1'], s=profile['marker_area'], edgecolor='black', linewidth=profile['marker_edge_width'], color='#4C78A8', label='Shallow Transformer', zorder=3)
    ax.scatter(llm['infer_windows_per_sec_bench'], llm['macro_f1'], s=profile['marker_area'], marker='s', edgecolor='black', linewidth=profile['marker_edge_width'], color='#E45756', label='ModernBERT', zorder=3)
    ax.plot(shallow['infer_windows_per_sec_bench'], shallow['macro_f1'], color='#4C78A8', linewidth=profile['line_width'], zorder=1)
    ax.plot(llm['infer_windows_per_sec_bench'], llm['macro_f1'], color='#E45756', linewidth=profile['line_width'], zorder=1)
    ax.set_xscale('log')
    ax.set_xlim(*PARETO_FIXED_XLIM)
    ax.set_ylim(*PARETO_FIXED_YLIM)
    leader_labels = leader_labels or set()
    if show_labels:
        for _, r in shallow.iterrows():
            tok = int(r['max_len_or_tokens'])
            if tok not in SELECTED_SHALLOW_LABELS:
                continue
            _add_selected_label(ax, r['infer_windows_per_sec_bench'], r['macro_f1'], f'{tok}', SELECTED_SHALLOW_OFFSETS[tok], profile, use_halo=use_halo, leader=('shallow', tok) in leader_labels)
        for _, r in llm.iterrows():
            tok = int(r['max_len_or_tokens'])
            if tok not in SELECTED_LLM_LABELS:
                continue
            _add_selected_label(ax, r['infer_windows_per_sec_bench'], r['macro_f1'], f'{tok}', SELECTED_LLM_OFFSETS[tok], profile, use_halo=use_halo, leader=('llm', tok) in leader_labels)
    ax.set_xlabel(profile.get('throughput_xlabel', 'Throughput (windows/s)'), labelpad=profile['xlabel_pad'])
    ax.set_ylabel('Macro-F1 (↑ better)', labelpad=profile['ylabel_pad'])
    ax.grid(alpha=0.3, linestyle=':', linewidth=profile['grid_linewidth'])
    ax.set_axisbelow(True)
    ax.legend(loc='lower right', frameon=True, fontsize=profile['legend_fontsize'], handlelength=profile['legend_handlelength'], borderpad=profile['legend_borderpad'], labelspacing=profile['legend_labelspacing'], handletextpad=profile['legend_handletextpad'])
    ax.tick_params(axis='both', pad=profile['tick_pad'], length=profile['tick_length'], width=profile['tick_width'])
    fig.subplots_adjust(left=profile['left'], right=profile['right'], top=profile['top'], bottom=profile['bottom'])
    return (fig, ax)

def _save_pareto_selected_label_variant(name, aliases, figsize, profile, out_dir, use_halo=False, show_labels=True, leader_labels=None):
    result = {'name': name, 'aliases': aliases, 'figsize': figsize, 'profile': profile, 'use_halo': use_halo, 'show_labels': show_labels, 'leader_labels': leader_labels or set()}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fig, ax = _plot_pareto_selected_label_variant(figsize, profile, use_halo=use_halo, show_labels=show_labels, leader_labels=leader_labels)
        paths = []
        for stem in [name] + aliases:
            pdf_path = out_dir / f'{stem}.pdf'
            png_path = out_dir / f'{stem}.png'
            fig.savefig(pdf_path, bbox_inches='tight', pad_inches=profile['pad_inches'], dpi=300)
            fig.savefig(png_path, bbox_inches='tight', pad_inches=profile['pad_inches'], dpi=400)
            paths.extend([pdf_path, png_path])
        result.update({'limits': _format_axis_limits(ax), 'warnings': [str(w.message) for w in caught], 'paths': paths})
        plt.close(fig)
    return result

def run_pareto_selected_label_test():
    out_dir = Path(str(REPO_ROOT / 'outputs/revision_plotting/fig7_selected_label_test'))
    out_dir.mkdir(parents=True, exist_ok=True)
    selected_profile = {'font_size': 7.0, 'axis_label_fontsize': 7.0, 'tick_fontsize': 6.0, 'legend_fontsize': 5.8, 'point_label_fontsize': 5.7, 'point_label_weight': 'semibold', 'line_width': 0.9, 'marker_area': 24, 'marker_edge_width': 0.42, 'grid_linewidth': 0.3, 'legend_handlelength': 1.05, 'legend_borderpad': 0.22, 'legend_labelspacing': 0.18, 'legend_handletextpad': 0.3, 'xlabel_pad': 1.0, 'ylabel_pad': 1.0, 'tick_pad': 1.0, 'tick_length': 2.0, 'tick_width': 0.55, 'left': 0.18, 'right': 0.975, 'top': 0.96, 'bottom': 0.2, 'pad_inches': 0.02}
    taller_profile = {**selected_profile, 'top': 0.965, 'bottom': 0.19}
    nolabel_profile = {**selected_profile, 'marker_area': 25, 'line_width': 0.95}
    variants = [('fig07_efficiency_frontier_selected_nohalo_h155', ['fig_pareto_tradeoff_selected_nohalo_h155'], (3.2, 1.55), selected_profile, False, True, set()), ('fig07_efficiency_frontier_selected_halo_h155', ['fig_pareto_tradeoff_selected_halo_h155'], (3.2, 1.55), selected_profile, True, True, set()), ('fig07_efficiency_frontier_selected_h165', ['fig_pareto_tradeoff_selected_h165'], (3.2, 1.65), taller_profile, True, True, set()), ('fig07_efficiency_frontier_nolabel_h155', [], (3.2, 1.55), nolabel_profile, False, False, set())]
    results = [_save_pareto_selected_label_variant(name, aliases, figsize, profile, out_dir, use_halo=use_halo, show_labels=show_labels, leader_labels=leader_labels) for name, aliases, figsize, profile, use_halo, show_labels, leader_labels in variants]
    pass
    pass
    pass
    pass
    pass
    for result in results:
        profile = result['profile']
        shown = 'none' if not result['show_labels'] else f'shallow={sorted(SELECTED_SHALLOW_LABELS)}, ModernBERT={sorted(SELECTED_LLM_LABELS)}'
        pass
        pass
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
CALLOUT_SHALLOW_OFFSETS = {128: (8, 4), 256: (6, 7), 384: (-7, -8), 512: (0, 8), 768: (-8, 7), 1024: (-8, -8)}
CALLOUT_LLM_OFFSETS = {4096: (-9, 0), 2048: (-5, 8), 1536: (-10, 0), 1024: (10, 0), 512: (-8, -8), 256: (8, -8), 128: (0, -9), 64: (8, 8)}
CALLOUT_LEADERS_BASE = {('shallow', 128), ('shallow', 256), ('shallow', 384), ('shallow', 768), ('shallow', 1024), ('llm', 4096), ('llm', 2048), ('llm', 1536), ('llm', 1024), ('llm', 512), ('llm', 256), ('llm', 128), ('llm', 64)}

def _add_callout_label(ax, x, y, label, xytext, profile, leader=True):
    arrowprops = None
    if leader:
        arrowprops = dict(arrowstyle='-', color='0.45', lw=profile['leader_width'], alpha=0.65, shrinkA=0, shrinkB=2)
    return ax.annotate(label, xy=(x, y), xytext=xytext, textcoords='offset points', ha='center', va='center', fontsize=profile['point_label_fontsize'], fontweight=profile['point_label_weight'], color='black', bbox=dict(boxstyle='round,pad=0.08', facecolor='white', edgecolor='none', alpha=0.72), arrowprops=arrowprops, zorder=6)

def _plot_pareto_callout_variant(figsize, profile):
    _apply_pareto_rc(profile)
    fig, ax = plt.subplots(figsize=figsize)
    shallow_scatter = ax.scatter(shallow['infer_windows_per_sec_bench'], shallow['macro_f1'], s=profile['marker_area'], edgecolor='black', linewidth=profile['marker_edge_width'], color='#4C78A8', label='Shallow Transformer', zorder=3)
    llm_scatter = ax.scatter(llm['infer_windows_per_sec_bench'], llm['macro_f1'], s=profile['marker_area'], marker='s', edgecolor='black', linewidth=profile['marker_edge_width'], color='#E45756', label='ModernBERT', zorder=3)
    ax.plot(shallow['infer_windows_per_sec_bench'], shallow['macro_f1'], color='#4C78A8', linewidth=profile['line_width'], zorder=1)
    ax.plot(llm['infer_windows_per_sec_bench'], llm['macro_f1'], color='#E45756', linewidth=profile['line_width'], zorder=1)
    ax.set_xscale('log')
    ax.set_xlim(*PARETO_FIXED_XLIM)
    ax.set_ylim(*PARETO_FIXED_YLIM)
    labels = []
    for _, r in shallow.iterrows():
        tok = int(r['max_len_or_tokens'])
        labels.append(('shallow', tok, _add_callout_label(ax, r['infer_windows_per_sec_bench'], r['macro_f1'], f'{tok}', profile['shallow_offsets'][tok], profile, leader=('shallow', tok) in profile['leader_labels'])))
    for _, r in llm.iterrows():
        tok = int(r['max_len_or_tokens'])
        labels.append(('llm', tok, _add_callout_label(ax, r['infer_windows_per_sec_bench'], r['macro_f1'], f'{tok}', profile['llm_offsets'][tok], profile, leader=('llm', tok) in profile['leader_labels'])))
    ax.set_xlabel(profile.get('throughput_xlabel', 'Throughput (windows/s)'), labelpad=profile['xlabel_pad'])
    ax.set_ylabel('Macro-F1 (↑ better)', labelpad=profile['ylabel_pad'])
    ax.grid(alpha=0.3, linestyle=':', linewidth=profile['grid_linewidth'])
    ax.set_axisbelow(True)
    legend = ax.legend(loc='lower right', frameon=True, fontsize=profile['legend_fontsize'], handlelength=profile['legend_handlelength'], borderpad=profile['legend_borderpad'], labelspacing=profile['legend_labelspacing'], handletextpad=profile['legend_handletextpad'])
    ax.tick_params(axis='both', pad=profile['tick_pad'], length=profile['tick_length'], width=profile['tick_width'])
    fig.subplots_adjust(left=profile['left'], right=profile['right'], top=profile['top'], bottom=profile['bottom'])
    return (fig, ax, labels, legend)

def _bbox_overlap(a, b, pad=0.0):
    return not (a.x1 + pad < b.x0 or a.x0 - pad > b.x1 or a.y1 + pad < b.y0 or (a.y0 - pad > b.y1))

def _callout_layout_report(fig, ax, labels, legend):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ax_box = ax.get_window_extent(renderer=renderer)
    legend_box = legend.get_window_extent(renderer=renderer)
    label_boxes = []
    report = {'border_touches': [], 'legend_overlaps': [], 'label_overlaps': [], 'marker_overlaps': []}
    for family, tok, ann in labels:
        bbox = ann.get_window_extent(renderer=renderer)
        label_boxes.append((family, tok, bbox))
        if bbox.x0 <= ax_box.x0 + 1 or bbox.x1 >= ax_box.x1 - 1 or bbox.y0 <= ax_box.y0 + 1 or (bbox.y1 >= ax_box.y1 - 1):
            report['border_touches'].append((family, tok))
        if _bbox_overlap(bbox, legend_box, pad=1.0):
            report['legend_overlaps'].append((family, tok))
    marker_points = []
    for _, r in shallow.iterrows():
        marker_points.append(('shallow', int(r['max_len_or_tokens']), ax.transData.transform((r['infer_windows_per_sec_bench'], r['macro_f1']))))
    for _, r in llm.iterrows():
        marker_points.append(('llm', int(r['max_len_or_tokens']), ax.transData.transform((r['infer_windows_per_sec_bench'], r['macro_f1']))))
    marker_half = 2.3
    from matplotlib.transforms import Bbox
    for family, tok, bbox in label_boxes:
        for mfam, mtok, (mx, my) in marker_points:
            mb = Bbox.from_extents(mx - marker_half, my - marker_half, mx + marker_half, my + marker_half)
            if _bbox_overlap(bbox, mb, pad=0.5):
                report['marker_overlaps'].append((family, tok, mfam, mtok))
    for i, (family, tok, bbox) in enumerate(label_boxes):
        for family2, tok2, bbox2 in label_boxes[i + 1:]:
            if _bbox_overlap(bbox, bbox2, pad=1.0):
                report['label_overlaps'].append((family, tok, family2, tok2))
    return report

def _save_pareto_callout_variant(name, aliases, figsize, profile, out_dir):
    result = {'name': name, 'aliases': aliases, 'figsize': figsize, 'profile': profile}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fig, ax, labels, legend = _plot_pareto_callout_variant(figsize, profile)
        layout_report = _callout_layout_report(fig, ax, labels, legend)
        paths = []
        for stem in [name] + aliases:
            pdf_path = out_dir / f'{stem}.pdf'
            png_path = out_dir / f'{stem}.png'
            fig.savefig(pdf_path, bbox_inches='tight', pad_inches=profile['pad_inches'], dpi=300)
            fig.savefig(png_path, bbox_inches='tight', pad_inches=profile['pad_inches'], dpi=400)
            paths.extend([pdf_path, png_path])
        result.update({'limits': _format_axis_limits(ax), 'layout_report': layout_report, 'warnings': [str(w.message) for w in caught], 'paths': paths})
        plt.close(fig)
    return result

def run_pareto_callout_test():
    out_dir = Path(str(REPO_ROOT / 'outputs/revision_plotting/fig7_callout_test'))
    out_dir.mkdir(parents=True, exist_ok=True)
    common_offsets_shallow = {128: (18, -4), 256: (-18, 11), 384: (-22, -13), 512: (20, -10), 768: (-22, 3), 1024: (-20, -17)}
    common_offsets_llm = {4096: (-13, 6), 2048: (2, 17), 1536: (-24, 1), 1024: (20, 9), 512: (-21, -15), 256: (22, -16), 128: (-23, -8), 64: (23, 16)}
    base_profile = {'font_size': 7.0, 'axis_label_fontsize': 7.0, 'tick_fontsize': 6.0, 'legend_fontsize': 5.8, 'point_label_fontsize': 4.35, 'point_label_weight': 'semibold', 'line_width': 0.8, 'marker_area': 15, 'marker_edge_width': 0.38, 'grid_linewidth': 0.3, 'leader_width': 0.35, 'legend_handlelength': 1.05, 'legend_borderpad': 0.22, 'legend_labelspacing': 0.18, 'legend_handletextpad': 0.3, 'xlabel_pad': 1.0, 'ylabel_pad': 1.0, 'tick_pad': 1.0, 'tick_length': 2.0, 'tick_width': 0.55, 'left': 0.18, 'right': 0.975, 'top': 0.948, 'bottom': 0.2, 'pad_inches': 0.02, 'shallow_offsets': common_offsets_shallow, 'llm_offsets': common_offsets_llm, 'leader_labels': CALLOUT_LEADERS_BASE}
    h155_profile = {**base_profile, 'top': 0.94, 'bottom': 0.205}
    h170_profile = {**base_profile, 'top': 0.952, 'bottom': 0.195, 'point_label_fontsize': 4.45, 'marker_area': 16}
    variants = [('fig07_efficiency_frontier_all_callout_h165', ['fig_pareto_tradeoff_all_callout_h165'], (3.2, 1.65), base_profile), ('fig07_efficiency_frontier_all_callout_h155', ['fig_pareto_tradeoff_all_callout_h155'], (3.2, 1.55), h155_profile), ('fig07_efficiency_frontier_all_callout_h170', [], (3.2, 1.7), h170_profile)]
    results = [_save_pareto_callout_variant(*variant, out_dir) for variant in variants]
    pass
    pass
    pass
    pass
    for result in results:
        profile = result['profile']
        layout = result['layout_report']
        pass
        pass
        pass
        pass
        pass
        pass
        pass
        pass
        pass
        if layout['border_touches'] or layout['legend_overlaps'] or layout['label_overlaps'] or layout['marker_overlaps']:
            pass
        else:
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
REFINED_SHALLOW_OFFSETS = {1024: (-5, -4), 768: (-4, 4), 512: (5, 2), 384: (-6, -7), 256: (4, 4), 128: (4, -1)}
REFINED_SHALLOW_ALIGN = {1024: ('right', 'top'), 768: ('right', 'bottom'), 512: ('left', 'bottom'), 384: ('right', 'top'), 256: ('left', 'bottom'), 128: ('left', 'center')}
REFINED_LLM_OFFSETS = {4096: (-4, 0), 2048: (4, 7), 1536: (-7, 4), 1024: (6, 0), 512: (-5, -6), 256: (6, -5), 128: (-6, 4), 64: (6, -1)}
REFINED_LLM_ALIGN = {4096: ('right', 'center'), 2048: ('left', 'bottom'), 1536: ('right', 'bottom'), 1024: ('left', 'center'), 512: ('right', 'top'), 256: ('left', 'top'), 128: ('right', 'bottom'), 64: ('left', 'center')}
REFINED_LEADERS = {('shallow', 1024), ('shallow', 768), ('shallow', 384), ('shallow', 256), ('shallow', 128), ('llm', 4096), ('llm', 2048), ('llm', 1536), ('llm', 1024), ('llm', 512), ('llm', 256), ('llm', 128), ('llm', 64)}

def _refined_path_effects(profile):
    if not profile.get('use_halo', True):
        return None
    import matplotlib.patheffects as pe
    return [pe.withStroke(linewidth=profile['halo_width'], foreground='white')]

def _add_refined_callout_label(ax, x, y, label, xytext, align, profile, leader=True):
    arrowprops = None
    if leader:
        arrowprops = dict(arrowstyle='-', color='0.55', lw=profile['leader_width'], alpha=profile['leader_alpha'], shrinkA=0, shrinkB=profile['leader_shrink_b'])
    bbox = None
    if profile.get('use_tiny_box', False):
        bbox = dict(boxstyle='round,pad=0.04', facecolor='white', edgecolor='none', alpha=0.55)
    return ax.annotate(label, xy=(x, y), xytext=xytext, textcoords='offset points', ha=align[0], va=align[1], fontsize=profile['point_label_fontsize'], fontweight=profile['point_label_weight'], color='black', path_effects=_refined_path_effects(profile), bbox=bbox, arrowprops=arrowprops, zorder=6)

def _plot_pareto_callout_refined_variant(figsize, profile):
    _apply_pareto_rc(profile)
    fig, ax = plt.subplots(figsize=figsize)
    ax.scatter(shallow['infer_windows_per_sec_bench'], shallow['macro_f1'], s=profile['marker_area'], edgecolor='black', linewidth=profile['marker_edge_width'], color='#4C78A8', label='Shallow Transformer', zorder=3)
    ax.scatter(llm['infer_windows_per_sec_bench'], llm['macro_f1'], s=profile['marker_area'], marker='s', edgecolor='black', linewidth=profile['marker_edge_width'], color='#E45756', label='ModernBERT', zorder=3)
    ax.plot(shallow['infer_windows_per_sec_bench'], shallow['macro_f1'], color='#4C78A8', linewidth=profile['line_width'], zorder=1)
    ax.plot(llm['infer_windows_per_sec_bench'], llm['macro_f1'], color='#E45756', linewidth=profile['line_width'], zorder=1)
    ax.set_xscale('log')
    ax.set_xlim(*PARETO_FIXED_XLIM)
    ax.set_ylim(*PARETO_FIXED_YLIM)
    labels = []
    for _, r in shallow.iterrows():
        tok = int(r['max_len_or_tokens'])
        labels.append(('shallow', tok, _add_refined_callout_label(ax, r['infer_windows_per_sec_bench'], r['macro_f1'], f'{tok}', profile['shallow_offsets'][tok], profile['shallow_align'][tok], profile, leader=('shallow', tok) in profile['leader_labels'])))
    for _, r in llm.iterrows():
        tok = int(r['max_len_or_tokens'])
        labels.append(('llm', tok, _add_refined_callout_label(ax, r['infer_windows_per_sec_bench'], r['macro_f1'], f'{tok}', profile['llm_offsets'][tok], profile['llm_align'][tok], profile, leader=('llm', tok) in profile['leader_labels'])))
    ax.set_xlabel(profile.get('throughput_xlabel', 'Throughput (windows/s)'), labelpad=profile['xlabel_pad'])
    ax.set_ylabel('Macro-F1 (↑ better)', labelpad=profile['ylabel_pad'])
    ax.grid(alpha=0.3, linestyle=':', linewidth=profile['grid_linewidth'])
    ax.set_axisbelow(True)
    legend = ax.legend(loc='lower right', frameon=True, fontsize=profile['legend_fontsize'], handlelength=profile['legend_handlelength'], borderpad=profile['legend_borderpad'], labelspacing=profile['legend_labelspacing'], handletextpad=profile['legend_handletextpad'])
    ax.tick_params(axis='both', pad=profile['tick_pad'], length=profile['tick_length'], width=profile['tick_width'])
    fig.subplots_adjust(left=profile['left'], right=profile['right'], top=profile['top'], bottom=profile['bottom'])
    return (fig, ax, labels, legend)

def _save_pareto_callout_refined_variant(name, aliases, figsize, profile, out_dir):
    result = {'name': name, 'aliases': aliases, 'figsize': figsize, 'profile': profile}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fig, ax, labels, legend = _plot_pareto_callout_refined_variant(figsize, profile)
        layout_report = _callout_layout_report(fig, ax, labels, legend)
        paths = []
        for stem in [name] + aliases:
            pdf_path = out_dir / f'{stem}.pdf'
            png_path = out_dir / f'{stem}.png'
            fig.savefig(pdf_path, bbox_inches='tight', pad_inches=profile['pad_inches'], dpi=300)
            fig.savefig(png_path, bbox_inches='tight', pad_inches=profile['pad_inches'], dpi=400)
            paths.extend([pdf_path, png_path])
        result.update({'limits': _format_axis_limits(ax), 'layout_report': layout_report, 'warnings': [str(w.message) for w in caught], 'paths': paths})
        plt.close(fig)
    return result

def run_pareto_callout_refined_test():
    out_dir = Path(str(REPO_ROOT / 'outputs/revision_plotting/fig7_callout_refined'))
    out_dir.mkdir(parents=True, exist_ok=True)
    base_profile = {'font_size': 7.0, 'axis_label_fontsize': 7.0, 'tick_fontsize': 6.0, 'legend_fontsize': 5.8, 'point_label_fontsize': 4.7, 'point_label_weight': 'semibold', 'use_halo': True, 'halo_width': 0.8, 'use_tiny_box': False, 'line_width': 0.8, 'marker_area': 15, 'marker_edge_width': 0.38, 'grid_linewidth': 0.3, 'leader_width': 0.28, 'leader_alpha': 0.52, 'leader_shrink_b': 1.4, 'legend_handlelength': 1.05, 'legend_borderpad': 0.22, 'legend_labelspacing': 0.18, 'legend_handletextpad': 0.3, 'xlabel_pad': 1.0, 'ylabel_pad': 1.0, 'tick_pad': 1.0, 'tick_length': 2.0, 'tick_width': 0.55, 'left': 0.18, 'right': 0.975, 'top': 0.955, 'bottom': 0.2, 'pad_inches': 0.02, 'shallow_offsets': REFINED_SHALLOW_OFFSETS, 'shallow_align': REFINED_SHALLOW_ALIGN, 'llm_offsets': REFINED_LLM_OFFSETS, 'llm_align': REFINED_LLM_ALIGN, 'leader_labels': REFINED_LEADERS}
    h170_profile = {**base_profile, 'top': 0.96, 'bottom': 0.195, 'point_label_fontsize': 4.8, 'marker_area': 16}
    variants = [('fig07_efficiency_frontier_all_callout_refined_h165', ['fig_pareto_tradeoff_all_callout_refined_h165'], (3.2, 1.65), base_profile), ('fig07_efficiency_frontier_all_callout_refined_h170', ['fig_pareto_tradeoff_all_callout_refined_h170'], (3.2, 1.7), h170_profile)]
    results = [_save_pareto_callout_refined_variant(*variant, out_dir) for variant in variants]
    pass
    pass
    pass
    pass
    pass
    pass
    pass
    for result in results:
        profile = result['profile']
        layout = result['layout_report']
        pass
        pass
        pass
        pass
        pass
        pass
        pass
        pass
        pass
        pass
        pass
        if layout['border_touches'] or layout['legend_overlaps'] or layout['label_overlaps'] or layout['marker_overlaps']:
            pass
        else:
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
FINAL_TWEAK_SHALLOW_OFFSETS = {1024: (-5, -4), 768: (-3, 3), 512: (4, 1), 384: (-4, -5), 256: (3, 3), 128: (4, -1)}
FINAL_TWEAK_SHALLOW_ALIGN = {1024: ('right', 'top'), 768: ('right', 'bottom'), 512: ('left', 'bottom'), 384: ('right', 'top'), 256: ('left', 'bottom'), 128: ('left', 'center')}
FINAL_TWEAK_LLM_OFFSETS = {4096: (-4, 0), 2048: (4, 7), 1536: (-5, 1), 1024: (5, 0), 512: (-5, -8), 256: (4, -3), 128: (-3, -3), 64: (4, 1)}
FINAL_TWEAK_LLM_ALIGN = {4096: ('right', 'center'), 2048: ('left', 'bottom'), 1536: ('right', 'bottom'), 1024: ('left', 'center'), 512: ('right', 'top'), 256: ('left', 'top'), 128: ('right', 'top'), 64: ('left', 'center')}
FINAL_TWEAK_LEADERS = {('shallow', 1024), ('shallow', 768), ('shallow', 512), ('shallow', 384), ('shallow', 256), ('shallow', 128), ('llm', 4096), ('llm', 2048), ('llm', 1536), ('llm', 1024), ('llm', 512), ('llm', 256), ('llm', 128), ('llm', 64)}

def run_pareto_callout_final_tweak():
    out_dir = Path(str(REPO_ROOT / 'outputs/revision_plotting/fig7_callout_final_tweak'))
    out_dir.mkdir(parents=True, exist_ok=True)
    base_profile = {'font_size': 7.0, 'axis_label_fontsize': 7.0, 'tick_fontsize': 6.0, 'legend_fontsize': 5.8, 'point_label_fontsize': 4.7, 'point_label_weight': 'semibold', 'use_halo': True, 'halo_width': 0.8, 'use_tiny_box': False, 'line_width': 0.8, 'marker_area': 15, 'marker_edge_width': 0.38, 'grid_linewidth': 0.3, 'leader_width': 0.32, 'leader_alpha': 0.62, 'leader_shrink_b': 1.3, 'legend_handlelength': 1.05, 'legend_borderpad': 0.22, 'legend_labelspacing': 0.18, 'legend_handletextpad': 0.3, 'xlabel_pad': 1.0, 'ylabel_pad': 1.0, 'tick_pad': 1.0, 'tick_length': 2.0, 'tick_width': 0.55, 'left': 0.18, 'right': 0.975, 'top': 0.955, 'bottom': 0.2, 'pad_inches': 0.02, 'shallow_offsets': FINAL_TWEAK_SHALLOW_OFFSETS, 'shallow_align': FINAL_TWEAK_SHALLOW_ALIGN, 'llm_offsets': FINAL_TWEAK_LLM_OFFSETS, 'llm_align': FINAL_TWEAK_LLM_ALIGN, 'leader_labels': FINAL_TWEAK_LEADERS}
    h170_profile = {**base_profile, 'top': 0.96, 'bottom': 0.195, 'point_label_fontsize': 4.8, 'marker_area': 16}
    variants = [('fig07_efficiency_frontier_all_callout_final_h170', ['fig_pareto_tradeoff_all_callout_final_h170'], (3.2, 1.7), h170_profile), ('fig07_efficiency_frontier_all_callout_final_h165', ['fig_pareto_tradeoff_all_callout_final_h165'], (3.2, 1.65), base_profile)]
    results = [_save_pareto_callout_refined_variant(*variant, out_dir) for variant in variants]
    pass
    pass
    pass
    pass
    pass
    pass
    pass
    pass
    for result in results:
        profile = result['profile']
        layout = result['layout_report']
        pass
        pass
        pass
        pass
        pass
        pass
        pass
        pass
        pass
        pass
        pass
        if layout['border_touches'] or layout['legend_overlaps'] or layout['label_overlaps'] or layout['marker_overlaps']:
            pass
        else:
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
LAST_PASS_SHALLOW_OFFSETS = {1024: (-5, -4), 768: (-2, 2), 512: (5, 1), 384: (-3, -4), 256: (3, 2), 128: (4, -1)}
LAST_PASS_SHALLOW_ALIGN = {1024: ('right', 'top'), 768: ('right', 'bottom'), 512: ('left', 'bottom'), 384: ('right', 'top'), 256: ('left', 'bottom'), 128: ('left', 'center')}
LAST_PASS_LLM_OFFSETS = {4096: (-4, 0), 2048: (3, 5), 1536: (-5, 1), 1024: (5, 0), 512: (-5, -8), 256: (3, -2), 128: (-3, -3), 64: (4, 1)}
LAST_PASS_LLM_ALIGN = {4096: ('right', 'center'), 2048: ('left', 'bottom'), 1536: ('right', 'bottom'), 1024: ('left', 'center'), 512: ('right', 'top'), 256: ('left', 'top'), 128: ('right', 'top'), 64: ('left', 'center')}
LAST_PASS_LEADERS = {('shallow', 1024), ('shallow', 768), ('shallow', 512), ('shallow', 384), ('shallow', 256), ('shallow', 128), ('llm', 4096), ('llm', 2048), ('llm', 1536), ('llm', 1024), ('llm', 512), ('llm', 256), ('llm', 128), ('llm', 64)}

def run_pareto_callout_last_pass():
    out_dir = Path(str(REPO_ROOT / 'outputs/revision_plotting/fig7_callout_last_pass'))
    out_dir.mkdir(parents=True, exist_ok=True)
    profile = {'font_size': 7.0, 'axis_label_fontsize': 7.0, 'tick_fontsize': 6.0, 'legend_fontsize': 5.8, 'point_label_fontsize': 4.8, 'point_label_weight': 'semibold', 'use_halo': True, 'halo_width': 0.8, 'use_tiny_box': False, 'line_width': 0.8, 'marker_area': 16, 'marker_edge_width': 0.38, 'grid_linewidth': 0.3, 'leader_width': 0.36, 'leader_alpha': 0.75, 'leader_zorder': 4, 'leader_shrink_b': 2.0, 'legend_handlelength': 1.05, 'legend_borderpad': 0.22, 'legend_labelspacing': 0.18, 'legend_handletextpad': 0.3, 'xlabel_pad': 1.0, 'ylabel_pad': 1.0, 'tick_pad': 1.0, 'tick_length': 2.0, 'tick_width': 0.55, 'left': 0.18, 'right': 0.975, 'top': 0.96, 'bottom': 0.195, 'pad_inches': 0.02, 'shallow_offsets': LAST_PASS_SHALLOW_OFFSETS, 'shallow_align': LAST_PASS_SHALLOW_ALIGN, 'llm_offsets': LAST_PASS_LLM_OFFSETS, 'llm_align': LAST_PASS_LLM_ALIGN, 'leader_labels': LAST_PASS_LEADERS}
    result = _save_pareto_callout_refined_variant('fig07_efficiency_frontier_all_callout_last_h170', ['fig_pareto_tradeoff_all_callout_last_h170'], (3.2, 1.7), profile, out_dir)
    pass
    pass
    pass
    pass
    pass
    pass
    pass
    pass
    pass
    pass
    pass
    pass
    pass
    pass
    pass
    pass
    pass
    pass
    pass
    if result['layout_report']['border_touches'] or result['layout_report']['legend_overlaps'] or result['layout_report']['label_overlaps'] or result['layout_report']['marker_overlaps']:
        pass
    else:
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
ULTRA_FINAL_SHALLOW_OFFSETS = dict(LAST_PASS_SHALLOW_OFFSETS)
ULTRA_FINAL_SHALLOW_OFFSETS[768] = (0, 3)
ULTRA_FINAL_SHALLOW_ALIGN = dict(LAST_PASS_SHALLOW_ALIGN)
ULTRA_FINAL_SHALLOW_ALIGN[768] = ('center', 'bottom')
ULTRA_FINAL_LLM_OFFSETS = dict(LAST_PASS_LLM_OFFSETS)
ULTRA_FINAL_LLM_OFFSETS[1536] = (-5, -2)
ULTRA_FINAL_LLM_ALIGN = dict(LAST_PASS_LLM_ALIGN)
ULTRA_FINAL_LLM_ALIGN[1536] = ('right', 'top')

def run_pareto_callout_ultra_final():
    out_dir = Path(str(REPO_ROOT / 'outputs/revision_plotting/fig7_callout_ultra_final'))
    out_dir.mkdir(parents=True, exist_ok=True)
    profile = {'font_size': 7.0, 'axis_label_fontsize': 7.0, 'tick_fontsize': 6.0, 'legend_fontsize': 5.8, 'point_label_fontsize': 4.8, 'point_label_weight': 'semibold', 'use_halo': True, 'halo_width': 0.8, 'use_tiny_box': False, 'line_width': 0.8, 'marker_area': 16, 'marker_edge_width': 0.38, 'grid_linewidth': 0.3, 'leader_width': 0.36, 'leader_alpha': 0.75, 'leader_zorder': 4, 'leader_shrink_b': 2.0, 'legend_handlelength': 1.05, 'legend_borderpad': 0.22, 'legend_labelspacing': 0.18, 'legend_handletextpad': 0.3, 'xlabel_pad': 1.0, 'ylabel_pad': 1.0, 'tick_pad': 1.0, 'tick_length': 2.0, 'tick_width': 0.55, 'left': 0.18, 'right': 0.975, 'top': 0.96, 'bottom': 0.195, 'pad_inches': 0.02, 'shallow_offsets': ULTRA_FINAL_SHALLOW_OFFSETS, 'shallow_align': ULTRA_FINAL_SHALLOW_ALIGN, 'llm_offsets': ULTRA_FINAL_LLM_OFFSETS, 'llm_align': ULTRA_FINAL_LLM_ALIGN, 'leader_labels': LAST_PASS_LEADERS}
    result = _save_pareto_callout_refined_variant('fig07_efficiency_frontier_all_callout_ultra_final_h170', ['fig_pareto_tradeoff_all_callout_ultra_final_h170'], (3.2, 1.7), profile, out_dir)
    pass
    pass
    pass
    pass
    pass
    pass
    pass
    pass
    pass
    pass
    pass
    pass
    pass
    if result['layout_report']['border_touches'] or result['layout_report']['legend_overlaps'] or result['layout_report']['label_overlaps'] or result['layout_report']['marker_overlaps']:
        pass
    else:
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

def run_label_text_fixes():
    out_dir = Path(str(REPO_ROOT / 'outputs/revision_plotting/fig6_fig7_label_fix_fig8_size_test'))
    out_dir.mkdir(parents=True, exist_ok=True)
    fig6_profile = {'font_size': 7.0, 'axis_label_fontsize': 7.0, 'tick_fontsize': 6.0, 'legend_fontsize': 5.8, 'line_width': 1.15, 'marker_size': 3.2, 'marker_edge_width': 0.55, 'grid_linewidth': 0.32, 'legend_handlelength': 1.15, 'legend_columnspacing': 0.55, 'legend_handletextpad': 0.35, 'legend_borderpad': 0.24, 'legend_labelspacing': 0.22, 'xlabel_pad': 1.0, 'ylabel_pad': 1.0, 'tick_pad': 1.0, 'tick_length': 2.0, 'tick_width': 0.55, 'left': 0.17, 'right': 0.985, 'top': 0.985, 'bottom': 0.16, 'hspace': 0.08, 'pad_inches': 0.02, 'throughput_ylabel': 'Throughput\n(windows/s)'}
    fig6_result = _save_context_tradeoff_refined_variant('fig06_context_efficiency_label_fixed', ['fig_context_tradeoff_label_fixed'], (3.35, 2.05), fig6_profile, out_dir)
    fig7_profile = {'font_size': 7.0, 'axis_label_fontsize': 7.0, 'tick_fontsize': 6.0, 'legend_fontsize': 5.8, 'point_label_fontsize': 4.8, 'point_label_weight': 'semibold', 'use_halo': True, 'halo_width': 0.8, 'use_tiny_box': False, 'line_width': 0.8, 'marker_area': 16, 'marker_edge_width': 0.38, 'grid_linewidth': 0.3, 'leader_width': 0.36, 'leader_alpha': 0.75, 'leader_zorder': 4, 'leader_shrink_b': 2.0, 'legend_handlelength': 1.05, 'legend_borderpad': 0.22, 'legend_labelspacing': 0.18, 'legend_handletextpad': 0.3, 'xlabel_pad': 1.0, 'ylabel_pad': 1.0, 'tick_pad': 1.0, 'tick_length': 2.0, 'tick_width': 0.55, 'left': 0.18, 'right': 0.975, 'top': 0.96, 'bottom': 0.195, 'pad_inches': 0.02, 'shallow_offsets': ULTRA_FINAL_SHALLOW_OFFSETS, 'shallow_align': ULTRA_FINAL_SHALLOW_ALIGN, 'llm_offsets': ULTRA_FINAL_LLM_OFFSETS, 'llm_align': ULTRA_FINAL_LLM_ALIGN, 'leader_labels': LAST_PASS_LEADERS, 'throughput_xlabel': 'Throughput (windows/s)'}
    fig7_result = _save_pareto_callout_refined_variant('fig07_efficiency_frontier_label_fixed', ['fig_pareto_tradeoff_label_fixed'], (3.2, 1.7), fig7_profile, out_dir)
    pass
    pass
    pass
    pass
    pass
    pass
    pass
    for path in fig6_result['paths']:
        pass
        if path.suffix == '.png':
            pass
    pass
    pass
    pass
    pass
    pass
    pass
    for path in fig7_result['paths']:
        pass
        if path.suffix == '.png':
            pass
parser = argparse.ArgumentParser(add_help=False)
parser.add_argument('--size-test', action='store_true')
parser.add_argument('--size-test-v2', action='store_true')
parser.add_argument('--pareto-size-test', action='store_true')
parser.add_argument('--pareto-halo-test', action='store_true')
parser.add_argument('--pareto-selected-label-test', action='store_true')
parser.add_argument('--pareto-callout-test', action='store_true')
parser.add_argument('--pareto-callout-refined-test', action='store_true')
parser.add_argument('--pareto-callout-final-tweak', action='store_true')
parser.add_argument('--pareto-callout-last-pass', action='store_true')
parser.add_argument('--pareto-callout-ultra-final', action='store_true')
parser.add_argument('--label-text-fixes', action='store_true')
args, _ = parser.parse_known_args()
if args.label_text_fixes:
    run_label_text_fixes()
    sys.exit(0)
if args.pareto_callout_ultra_final:
    run_pareto_callout_ultra_final()
    sys.exit(0)
if args.pareto_callout_last_pass:
    run_pareto_callout_last_pass()
    sys.exit(0)
if args.pareto_callout_final_tweak:
    run_pareto_callout_final_tweak()
    sys.exit(0)
if args.pareto_callout_refined_test:
    run_pareto_callout_refined_test()
    sys.exit(0)
if args.pareto_callout_test:
    run_pareto_callout_test()
    sys.exit(0)
if args.pareto_selected_label_test:
    run_pareto_selected_label_test()
    sys.exit(0)
if args.pareto_halo_test:
    run_pareto_halo_test()
    sys.exit(0)
if args.pareto_size_test:
    run_pareto_size_test()
    sys.exit(0)
if args.size_test_v2:
    run_context_tradeoff_size_test_v2()
    sys.exit(0)
if args.size_test:
    run_context_tradeoff_size_test()
    sys.exit(0)

def add_annotation_with_connector(ax, x, y, label, x_offset, y_offset, color):
    """Add label with connector line to the actual point."""
    label_x = x + x_offset
    label_y = y + y_offset
    ax.annotate('', xy=(x, y), xytext=(label_x, label_y), arrowprops=dict(arrowstyle='-', color=color, linewidth=1.2, alpha=0.55, linestyle='--'), zorder=1)
    ax.text(label_x, label_y, label, fontsize=9, fontweight='bold', ha='center', va='center', bbox=dict(boxstyle='round,pad=0.35', facecolor='white', edgecolor='none', alpha=0.72), zorder=4)
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.7, 5.7), gridspec_kw={'height_ratios': [2, 1]}, sharex=False)
ax1.plot(shallow['max_len_or_tokens'], shallow['test_acc'], marker='o', linewidth=2, color='#4C78A8', markeredgecolor='black', markeredgewidth=1.2, label='Shallow Accuracy')
ax1.plot(shallow['max_len_or_tokens'], shallow['macro_f1'], marker='o', linestyle='--', linewidth=2, color='#F58518', markeredgecolor='black', markeredgewidth=1.2, label='Shallow Macro-F1')
ax1.plot(llm['max_len_or_tokens'], llm['test_acc'], marker='s', linewidth=2, color='#54A24B', markeredgecolor='black', markeredgewidth=1.2, label='ModernBERT Accuracy')
ax1.plot(llm['max_len_or_tokens'], llm['macro_f1'], marker='s', linestyle='--', linewidth=2, color='#E45756', markeredgecolor='black', markeredgewidth=1.2, label='ModernBERT Macro-F1')
ax1.set_ylabel('Detection Score')
ax1.set_ylim(0.55, 1.0)
ax1.grid(alpha=0.3, linestyle=':', linewidth=0.5)
ax1.set_axisbelow(True)
ax1.legend(ncol=2, loc='lower right', frameon=True, fontsize=11)
ax2.plot(shallow['max_len_or_tokens'], shallow['infer_windows_per_sec_bench'], marker='o', linewidth=2, color='#4C78A8', markeredgecolor='black', markeredgewidth=1.2, label='Shallow Transformer')
ax2.plot(llm['max_len_or_tokens'], llm['infer_windows_per_sec_bench'], marker='s', linewidth=2, color='#E45756', markeredgecolor='black', markeredgewidth=1.2, label='ModernBERT')
ax2.set_yscale('log')
ax2.set_xlabel('Context Length / Token Budget', fontsize=13)
ax2.set_ylabel('Throughput\n(windows/s)', fontsize=13)
ax2.grid(alpha=0.3, linestyle=':', linewidth=0.5)
ax2.set_axisbelow(True)
ax2.legend(loc='upper right', frameon=True, fontsize=11)
fig.subplots_adjust(left=0.14, right=0.98, top=0.98, bottom=0.1, hspace=0.22)
plt.savefig('fig_context_tradeoff_clean.pdf', bbox_inches='tight', dpi=300)
plt.savefig('fig_context_tradeoff_clean.png', dpi=400, bbox_inches='tight')
plt.close()
fig, ax = plt.subplots(figsize=(8.5, 5.2))
ax.scatter(shallow['infer_windows_per_sec_bench'], shallow['macro_f1'], s=110, edgecolor='black', color='#4C78A8', label='Shallow Transformer', zorder=3)
ax.scatter(llm['infer_windows_per_sec_bench'], llm['macro_f1'], s=110, marker='s', edgecolor='black', color='#E45756', label='ModernBERT', zorder=3)
ax.plot(shallow['infer_windows_per_sec_bench'], shallow['macro_f1'], color='#4C78A8', linewidth=1.5, zorder=1)
ax.plot(llm['infer_windows_per_sec_bench'], llm['macro_f1'], color='#E45756', linewidth=1.5, zorder=1)
ax.set_xscale('log')
xlim_data = ax.get_xlim()
ylim_data = ax.get_ylim()
x_data_range = np.log10(xlim_data[1]) - np.log10(xlim_data[0])
y_data_range = ylim_data[1] - ylim_data[0]
llm_placements = [(64, 450, 0.018), (128, -450, -0.017), (256, 1400, -0.0017), (512, -1200, -0.015), (1024, 600, 0.017), (1536, -900, -0.0145), (2048, 550, 0.018), (4096, -250, -0.011)]
llm_dict = {tok: (x_off, y_off) for tok, x_off, y_off in llm_placements}
shallow_placements = [(128, 2000, 0.031), (256, -2200, 0.024), (384, 2400, -0.0185), (512, -2600, 0.031), (768, 2200, 0.023), (1024, -2400, -0.0205)]
shallow_dict = {tok: (x_off, y_off) for tok, x_off, y_off in shallow_placements}
for idx, (_, r) in enumerate(llm.iterrows()):
    tok = int(r['max_len_or_tokens'])
    x_offset, y_offset = llm_dict.get(tok, (200, 0.008))
    add_annotation_with_connector(ax, r['infer_windows_per_sec_bench'], r['macro_f1'], f'{tok}', x_offset, y_offset, '#E45756')
for idx, (_, r) in enumerate(shallow.iterrows()):
    tok = int(r['max_len_or_tokens'])
    x_offset, y_offset = shallow_dict.get(tok, (500, 0.008))
    add_annotation_with_connector(ax, r['infer_windows_per_sec_bench'], r['macro_f1'], f'{tok}', x_offset, y_offset, '#4C78A8')
ax.set_xlabel('Throughput (windows/s)', fontsize=13)
ax.set_ylabel('Macro-F1 (↑ better)', fontsize=13)
ax.grid(alpha=0.3, linestyle=':', linewidth=0.5)
ax.set_axisbelow(True)
ax.legend(loc='lower right', frameon=True, fontsize=11)
ax.margins(x=0.15, y=0.12)
fig.subplots_adjust(left=0.12, right=0.96, top=0.96, bottom=0.13)
plt.savefig('fig_pareto_tradeoff_clean.pdf', bbox_inches='tight', dpi=300)
plt.savefig('fig_pareto_tradeoff_clean.png', dpi=400, bbox_inches='tight')
plt.close()
pass
pass
pass
