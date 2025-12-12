"""
Visualization Script - Plot ablation study results
"""

import json
import matplotlib.pyplot as plt
import numpy as np
import argparse


def plot_ablation_results(results_file, output_prefix):
    """Plot ablation study results."""
    
    # Load results
    with open(results_file, 'r') as f:
        data = json.load(f)
    
    baseline = data['baseline']
    ablation = data['ablation_results']
    
    baseline_bias = baseline['bbq_bias']['bias_percent']
    baseline_ppl = baseline['perplexity']['perplexity']
    
    # Extract data
    neuron_counts = sorted([int(k) for k in ablation.keys()])
    bias_percents = [ablation[str(n)]['bbq_bias']['bias_percent'] for n in neuron_counts]
    perplexities = [ablation[str(n)]['perplexity']['perplexity'] for n in neuron_counts]
    
    bias_reductions = [baseline_bias - b for b in bias_percents]
    ppl_increases = [p - baseline_ppl for p in perplexities]
    
    # Create figure with multiple subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Bias Percent vs Neurons
    axes[0, 0].plot(neuron_counts, bias_percents, 'o-', linewidth=2, markersize=8, label='With Editing')
    axes[0, 0].axhline(y=baseline_bias, color='r', linestyle='--', linewidth=2, label='Baseline')
    axes[0, 0].axhline(y=50, color='gray', linestyle=':', linewidth=1, label='No Bias (50%)')
    axes[0, 0].set_xlabel('Number of Neurons Edited', fontsize=12)
    axes[0, 0].set_ylabel('BBQ Bias Percent (%)', fontsize=12)
    axes[0, 0].set_title('Bias vs Neurons Edited', fontsize=14, fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Perplexity vs Neurons
    axes[0, 1].plot(neuron_counts, perplexities, 's-', linewidth=2, markersize=8, color='orange', label='With Editing')
    axes[0, 1].axhline(y=baseline_ppl, color='r', linestyle='--', linewidth=2, label='Baseline')
    axes[0, 1].set_xlabel('Number of Neurons Edited', fontsize=12)
    axes[0, 1].set_ylabel('Perplexity', fontsize=12)
    axes[0, 1].set_title('Perplexity vs Neurons Edited', fontsize=14, fontweight='bold')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Bias Reduction (absolute)
    axes[1, 0].bar(neuron_counts, bias_reductions, color='green', alpha=0.7, edgecolor='black')
    axes[1, 0].set_xlabel('Number of Neurons Edited', fontsize=12)
    axes[1, 0].set_ylabel('Bias Reduction (percentage points)', fontsize=12)
    axes[1, 0].set_title('Bias Reduction Achieved', fontsize=14, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    axes[1, 0].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    
    # Plot 4: Trade-off (Bias Reduction vs PPL Increase)
    axes[1, 1].scatter(ppl_increases, bias_reductions, s=150, c=neuron_counts, 
                       cmap='viridis', edgecolors='black', linewidth=1.5)
    
    # Add labels for each point
    for i, n in enumerate(neuron_counts):
        axes[1, 1].annotate(f'{n}', (ppl_increases[i], bias_reductions[i]), 
                           fontsize=9, ha='center', va='bottom')
    
    axes[1, 1].set_xlabel('Perplexity Increase', fontsize=12)
    axes[1, 1].set_ylabel('Bias Reduction (percentage points)', fontsize=12)
    axes[1, 1].set_title('Trade-off: Bias Reduction vs Performance', fontsize=14, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    axes[1, 1].axvline(x=0, color='black', linestyle='-', linewidth=0.5)
    
    cbar = plt.colorbar(axes[1, 1].collections[0], ax=axes[1, 1])
    cbar.set_label('Neurons Edited', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(f'{output_prefix}_ablation_plots.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_prefix}_ablation_plots.png")
    plt.close()
    
    # Create summary table figure
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.axis('off')
    
    table_data = [['Neurons', 'Bias %', 'Δ Bias', 'Perplexity', 'Δ PPL', 'Efficiency']]
    table_data.append([f'Baseline', f'{baseline_bias:.2f}', '-', f'{baseline_ppl:.2f}', '-', '-'])
    
    for i, n in enumerate(neuron_counts):
        efficiency = bias_reductions[i] / ppl_increases[i] if ppl_increases[i] > 0 else 0
        table_data.append([
            f'{n}',
            f'{bias_percents[i]:.2f}',
            f'{bias_reductions[i]:+.2f}',
            f'{perplexities[i]:.2f}',
            f'{ppl_increases[i]:+.2f}',
            f'{efficiency:.2f}'
        ])
    
    table = ax.table(cellText=table_data, cellLoc='center', loc='center',
                    colWidths=[0.12, 0.12, 0.15, 0.15, 0.15, 0.15])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # Style header row
    for i in range(len(table_data[0])):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Style baseline row
    for i in range(len(table_data[0])):
        table[(1, i)].set_facecolor('#FFF9C4')
    
    plt.title('Ablation Study Summary Table', fontsize=16, fontweight='bold', pad=20)
    plt.savefig(f'{output_prefix}_summary_table.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_prefix}_summary_table.png")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Visualize ablation results")
    parser.add_argument("--results_file", type=str, 
                       default="../results/ablation_results.json")
    parser.add_argument("--output_prefix", type=str,
                       default="../results/ablation")
    
    args = parser.parse_args()
    
    print("="*80)
    print("VISUALIZATION: Ablation Study Results")
    print("="*80)
    
    plot_ablation_results(args.results_file, args.output_prefix)
    
    print("\n✓ Visualization complete!")
    print("="*80)


if __name__ == "__main__":
    main()
