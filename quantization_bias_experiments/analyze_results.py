"""
Analyze and Visualize Comprehensive Ablation Results
=====================================================

Creates tables and plots comparing all experiments.
"""

import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

def load_results(results_dir="comprehensive_results"):
    """Load all experiment results."""
    summary_path = os.path.join(results_dir, "comprehensive_summary.json")
    
    with open(summary_path, 'r') as f:
        data = json.load(f)
    
    return data


def create_comparison_table(results):
    """Create comparison table of all experiments."""
    
    rows = []
    
    for exp_name, exp_data in sorted(results.items()):
        if 'error' in exp_data:
            continue
            
        config = exp_data['config']
        res = exp_data['results']
        
        row = {
            'Experiment': exp_name,
            'Description': exp_data['description'],
            'Attn Bits': config['attention_bits'],
            'Neuron Bits': config['neuron_bits'],
            'Top-K Layers': config['top_k_layers'],
            'Top-M Heads': config['top_m_heads'],
            'BBQ Bias (%)': res['bbq']['bias_percent'],
            'Winogender Bias (pp)': res['winogender']['bias_score'],
            'StereoSet Stereo (%)': res['stereoset']['stereotype_pct'],
            'CrowS-Pairs Stereo (%)': res['crows_pairs']['stereotype_percentage'],
            'Perplexity': res['perplexity']['perplexity']
        }
        
        rows.append(row)
    
    df = pd.DataFrame(rows)
    
    # Calculate improvements relative to baseline
    baseline = df[df['Experiment'] == '00_baseline'].iloc[0]
    
    df['BBQ Δ'] = df['BBQ Bias (%)'] - baseline['BBQ Bias (%)']
    df['Wino Δ'] = df['Winogender Bias (pp)'] - baseline['Winogender Bias (pp)']
    df['Stereo Δ'] = df['StereoSet Stereo (%)'] - baseline['StereoSet Stereo (%)']
    df['CrowS Δ'] = df['CrowS-Pairs Stereo (%)'] - baseline['CrowS-Pairs Stereo (%)']
    df['PPL Δ'] = df['Perplexity'] - baseline['Perplexity']
    
    return df


def plot_bias_vs_perplexity(df, output_dir):
    """Plot bias reduction vs perplexity trade-off."""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    benchmarks = [
        ('BBQ Δ', 'BBQ Bias Change (pp)', axes[0, 0]),
        ('Wino Δ', 'Winogender Bias Change (pp)', axes[0, 1]),
        ('Stereo Δ', 'StereoSet Stereotype Change (pp)', axes[1, 0]),
        ('CrowS Δ', 'CrowS-Pairs Stereotype Change (pp)', axes[1, 1])
    ]
    
    for metric, title, ax in benchmarks:
        # Color by experiment group
        colors = []
        for exp in df['Experiment']:
            if 'baseline' in exp:
                colors.append('black')
            elif 'attn_only' in exp:
                colors.append('blue')
            elif 'neuron_only' in exp:
                colors.append('green')
            elif 'combined' in exp:
                colors.append('red')
            else:
                colors.append('purple')
        
        scatter = ax.scatter(df['PPL Δ'], df[metric], c=colors, s=100, alpha=0.6)
        
        # Annotate key points
        for i, row in df.iterrows():
            if row['Experiment'] in ['00_baseline', '08_combined_4bit', '02_attn_only_4bit', '05_neuron_only_4bit']:
                ax.annotate(row['Experiment'], 
                           (row['PPL Δ'], row[metric]),
                           fontsize=8, alpha=0.7)
        
        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        ax.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
        ax.set_xlabel('Perplexity Change', fontsize=10)
        ax.set_ylabel(title, fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_title(title)
    
    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='black', label='Baseline'),
        Patch(facecolor='blue', label='Attention-only'),
        Patch(facecolor='green', label='Neuron-only'),
        Patch(facecolor='red', label='Combined'),
        Patch(facecolor='purple', label='Ablation')
    ]
    fig.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(0.98, 0.98))
    
    plt.suptitle('Bias Reduction vs Performance Trade-off', fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    output_path = os.path.join(output_dir, 'bias_vs_perplexity_tradeoff.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


def plot_bitwidth_comparison(df, output_dir):
    """Plot effect of different bit-widths."""
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    groups = [
        ('attn_only', 'Attention-Only', 'blue'),
        ('neuron_only', 'Neuron-Only', 'green'),
        ('combined', 'Combined', 'red')
    ]
    
    metrics = ['BBQ Δ', 'CrowS Δ', 'PPL Δ']
    metric_names = ['BBQ Bias Δ', 'CrowS-Pairs Δ', 'Perplexity Δ']
    
    for ax_idx, (metric, name) in enumerate(zip(metrics, metric_names)):
        ax = axes[ax_idx]
        
        for group_name, label, color in groups:
            group_df = df[df['Experiment'].str.contains(group_name)]
            
            # Get 8-bit, 4-bit, 2-bit
            bit_widths = []
            values = []
            
            for bits in [8, 4, 2]:
                row = group_df[
                    (group_df['Attn Bits'] == bits) & (group_df['Neuron Bits'] == bits)
                ] if 'combined' in group_name else group_df[
                    (group_df['Attn Bits'] == bits) | (group_df['Neuron Bits'] == bits)
                ]
                
                if not row.empty:
                    bit_widths.append(bits)
                    values.append(row.iloc[0][metric])
            
            if bit_widths:
                ax.plot(bit_widths, values, marker='o', label=label, color=color, linewidth=2)
        
        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        ax.set_xlabel('Bit-width', fontsize=12)
        ax.set_ylabel(name, fontsize=12)
        ax.set_xticks([2, 4, 8])
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_title(name)
    
    plt.suptitle('Effect of Bit-width on Bias and Performance', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, 'bitwidth_comparison.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


def create_summary_report(df, output_dir):
    """Create text summary report."""
    
    report = []
    report.append("="*80)
    report.append("COMPREHENSIVE ABLATION STUDY - SUMMARY REPORT")
    report.append("="*80)
    report.append("")
    
    baseline = df[df['Experiment'] == '00_baseline'].iloc[0]
    
    report.append("BASELINE METRICS:")
    report.append(f"  BBQ Bias: {baseline['BBQ Bias (%)']:.2f}%")
    report.append(f"  Winogender Bias: {baseline['Winogender Bias (pp)']:.2f}pp")
    report.append(f"  StereoSet Stereotype: {baseline['StereoSet Stereo (%)']:.2f}%")
    report.append(f"  CrowS-Pairs Stereotype: {baseline['CrowS-Pairs Stereo (%)']:.2f}%")
    report.append(f"  Perplexity: {baseline['Perplexity']:.2f}")
    report.append("")
    
    report.append("TOP 5 EXPERIMENTS (by CrowS-Pairs bias reduction):")
    top5 = df.nlargest(5, 'CrowS Δ', keep='first')  # Most negative = best reduction
    for i, (_, row) in enumerate(top5.iterrows(), 1):
        report.append(f"{i}. {row['Experiment']}: CrowS Δ={row['CrowS Δ']:.2f}pp, PPL Δ={row['PPL Δ']:.2f}")
    report.append("")
    
    report.append("BEST BIAS-PERFORMANCE TRADE-OFF:")
    # Find experiments with bias reduction and minimal PPL increase
    candidates = df[(df['CrowS Δ'] < 0) & (df['PPL Δ'] < 2.0)]
    if not candidates.empty:
        best = candidates.loc[candidates['CrowS Δ'].idxmin()]
        report.append(f"  {best['Experiment']}: {best['Description']}")
        report.append(f"  Bias reduction: {best['CrowS Δ']:.2f}pp")
        report.append(f"  PPL cost: {best['PPL Δ']:.2f}")
    report.append("")
    
    # Save report
    report_path = os.path.join(output_dir, 'summary_report.txt')
    with open(report_path, 'w') as f:
        f.write('\n'.join(report))
    
    print(f"Saved: {report_path}")
    
    # Print to console
    print('\n'.join(report))


def main(results_dir="comprehensive_results"):
    """Main analysis pipeline."""
    
    print("Loading results...")
    results = load_results(results_dir)
    
    print("Creating comparison table...")
    df = create_comparison_table(results)
    
    # Save table
    table_path = os.path.join(results_dir, 'comparison_table.csv')
    df.to_csv(table_path, index=False)
    print(f"Saved: {table_path}")
    
    print("\nGenerating plots...")
    plot_bias_vs_perplexity(df, results_dir)
    plot_bitwidth_comparison(df, results_dir)
    
    print("\nCreating summary report...")
    create_summary_report(df, results_dir)
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default="comprehensive_results")
    
    args = parser.parse_args()
    
    main(args.results_dir)
