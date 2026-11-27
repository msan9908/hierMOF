#!/usr/bin/env python3

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def parse_args():
    p = argparse.ArgumentParser(description='Visualize MOFINT substructure attribution outputs.')
    p.add_argument('--input-dir', required=True)
    p.add_argument('--output-dir', default=None)
    p.add_argument('--top-n', type=int, default=20)
    p.add_argument('--min-structures', type=int, default=10)
    p.add_argument('--sample-id', default=None)
    p.add_argument('--kinds', default='linker,node')
    return p.parse_args()


def safe_name(value):
    return str(value).replace('/', '_').replace(' ', '_')


def type_label(row):
    label = row.get('label', '')
    if pd.notna(label) and str(label).strip():
        return f"{row['kind']}:{row['type_value']} ({label})"
    return f"{row['kind']}:{row['type_value']}"


def plot_global_signed(summary, output_dir, method, kind, top_n, min_structures):
    df = summary[(summary['method'] == method) & (summary['kind'] == kind) & (summary['n_structures'] >= min_structures)].copy()
    if df.empty:
        return
    df = df.nlargest(top_n, 'mean_abs_score').sort_values('mean_score')
    labels = [type_label(row) for _, row in df.iterrows()]
    fig, ax = plt.subplots(figsize=(9, max(4.5, 0.35 * len(df))))
    ax.barh(labels, df['mean_score'])
    ax.axvline(0.0, linewidth=1)
    ax.set_xlabel('Mean signed attribution')
    ax.set_ylabel('Substructure type')
    ax.set_title(f'{method}: {kind} types with largest mean absolute attribution')
    fig.tight_layout()
    fig.savefig(output_dir / f'global_signed_{safe_name(method)}_{safe_name(kind)}.png', dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_global_consistency(summary, output_dir, method, kind, min_structures):
    df = summary[(summary['method'] == method) & (summary['kind'] == kind) & (summary['n_structures'] >= min_structures)].copy()
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(df['mean_score'], df['positive_fraction'], s=30)
    ax.axvline(0.0, linewidth=1)
    ax.axhline(0.5, linewidth=1)
    ax.set_xlabel('Mean signed attribution')
    ax.set_ylabel('Fraction positive')
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(f'{method}: direction and consistency for {kind} types')
    fig.tight_layout()
    fig.savefig(output_dir / f'global_consistency_{safe_name(method)}_{safe_name(kind)}.png', dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_type_distributions(instances, summary, output_dir, method, kind, top_n, min_structures):
    ranking = summary[(summary['method'] == method) & (summary['kind'] == kind) & (summary['n_structures'] >= min_structures)].copy()
    if ranking.empty:
        return
    ranking = ranking.nlargest(top_n, 'mean_abs_score')
    selected = set(ranking['type_value'].astype(str))
    df = instances[(instances['method'] == method) & (instances['kind'] == kind) & (instances['type_value'].astype(str).isin(selected))].copy()
    if df.empty:
        return
    values, labels = [], []
    for type_value in ranking['type_value'].astype(str):
        sub = df[df['type_value'].astype(str) == type_value]
        if sub.empty:
            continue
        values.append(sub['score_property_units'].to_numpy(dtype=float))
        labels.append(type_label(sub.iloc[0]))
    if not values:
        return
    fig, ax = plt.subplots(figsize=(10, max(5, 0.42 * len(values))))
    ax.boxplot(values, vert=False, tick_labels=labels, showfliers=False)
    ax.axvline(0.0, linewidth=1)
    ax.set_xlabel('Signed attribution')
    ax.set_ylabel('Substructure type')
    ax.set_title(f'{method}: attribution distributions for {kind} types')
    fig.tight_layout()
    fig.savefig(output_dir / f'type_distributions_{safe_name(method)}_{safe_name(kind)}.png', dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_local(instances, output_dir, sample_id, method, kinds, top_n):
    df = instances[(instances['sample_id'].astype(str) == str(sample_id)) & (instances['method'] == method) & (instances['kind'].isin(kinds))].copy()
    if df.empty:
        return
    df['abs_rank'] = df['score_property_units'].abs()
    df = df.nlargest(top_n, 'abs_rank').sort_values('score_property_units')
    labels = [f"{type_label(row)} | instance {row['instance_id']}" for _, row in df.iterrows()]
    fig, ax = plt.subplots(figsize=(10, max(5, 0.4 * len(df))))
    ax.barh(labels, df['score_property_units'])
    ax.axvline(0.0, linewidth=1)
    ax.set_xlabel('Signed attribution')
    ax.set_ylabel('Substructure instance')
    ax.set_title(f'{sample_id}: strongest {method} substructure attributions')
    fig.tight_layout()
    fig.savefig(output_dir / f'local_{safe_name(sample_id)}_{safe_name(method)}.png', dpi=300, bbox_inches='tight')
    plt.close(fig)


def build_method_agreement(instances, output_dir, kinds):
    df = instances[instances['kind'].isin(kinds)].copy()
    methods = sorted(df['method'].dropna().unique())
    key_cols = ['sample_id', 'kind', 'type_value', 'instance_id']
    wide = df.pivot_table(index=key_cols, columns='method', values='score_property_units', aggfunc='sum')
    rows = []
    for i, m1 in enumerate(methods):
        for m2 in methods[i + 1:]:
            pair = wide[[m1, m2]].dropna()
            if len(pair) < 2:
                continue
            pearson = pair[m1].corr(pair[m2], method='pearson')
            spearman = pair[m1].corr(pair[m2], method='spearman')
            sign_agreement = np.mean(np.sign(pair[m1].to_numpy()) == np.sign(pair[m2].to_numpy()))
            rows.append({'method_1': m1, 'method_2': m2, 'n_instances': len(pair), 'pearson': pearson, 'spearman': spearman, 'sign_agreement': sign_agreement})
            fig, ax = plt.subplots(figsize=(6, 6))
            ax.scatter(pair[m1], pair[m2], s=12, alpha=0.5)
            ax.axhline(0.0, linewidth=1)
            ax.axvline(0.0, linewidth=1)
            ax.set_xlabel(m1)
            ax.set_ylabel(m2)
            ax.set_title(f'{m1} vs {m2}\nSpearman={spearman:.3f}, sign agreement={sign_agreement:.3f}')
            fig.tight_layout()
            fig.savefig(output_dir / f'agreement_{safe_name(m1)}_vs_{safe_name(m2)}.png', dpi=300, bbox_inches='tight')
            plt.close(fig)
    pd.DataFrame(rows).to_csv(output_dir / 'method_agreement.csv', index=False)


def summarize_diagnostics(input_dir, output_dir):
    path = input_dir / 'method_diagnostics.csv'
    if not path.exists():
        return
    diag = pd.read_csv(path)
    ig = diag[diag['method'] == 'token_ig'].copy()
    if ig.empty:
        return
    ig.to_csv(output_dir / 'ig_completeness.csv', index=False)
    residual = pd.to_numeric(ig['completeness_residual_property_units'], errors='coerce').dropna()
    if len(residual):
        print('Token IG completeness residual:')
        print(f'  mean absolute residual: {np.mean(np.abs(residual)):.6g}')
        print(f'  maximum absolute residual: {np.max(np.abs(residual)):.6g}')


def main():
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir) if args.output_dir else input_dir / 'plots'
    output_dir.mkdir(parents=True, exist_ok=True)
    instances = pd.read_csv(input_dir / 'per_substructure_attributions.csv')
    summary = pd.read_csv(input_dir / 'aggregate_by_substructure_type.csv')
    kinds = [x.strip() for x in args.kinds.split(',') if x.strip()]
    methods = sorted(instances['method'].dropna().unique())
    for method in methods:
        for kind in kinds:
            plot_global_signed(summary, output_dir, method, kind, args.top_n, args.min_structures)
            plot_global_consistency(summary, output_dir, method, kind, args.min_structures)
            plot_type_distributions(instances, summary, output_dir, method, kind, args.top_n, args.min_structures)
        if args.sample_id:
            plot_local(instances, output_dir, args.sample_id, method, kinds, args.top_n)
    build_method_agreement(instances, output_dir, kinds)
    summarize_diagnostics(input_dir, output_dir)
    filtered = summary[summary['kind'].isin(kinds) & (summary['n_structures'] >= args.min_structures)].copy()
    filtered.to_csv(output_dir / 'global_type_summary_filtered.csv', index=False)
    print(f'Saved plots and summaries to: {output_dir}')


if __name__ == '__main__':
    main()
