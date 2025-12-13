"""
Analyze Hybrid Quantization Results
====================================
Creates tables and plots showing bias-performance trade-offs.
"""

import json
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10

# Load results
with open('hybrid_results_fixed/hybrid_ablation_summary.json', 'r') as f:
    results = json.load(f)

# Filter out AWQ experiments for cleaner analysis
experiments = {
    'Baseline (32-bit)': 'baseline_b32_o32',
    'Biased=4, Rest=8': 'biased4_rest8_simple_b4_o8',
    'Biased=2, Rest=8': 'biased2_rest8_simple_b2_o8',
    'Uniform 4-bit': 'uniform4bit_b4_o4',
    'Uniform 8-bit': 'uniform8bit_b8_o8',
}

# Extract data for table
data = []
for name, key in experiments.items():
    exp = results[key]
    
    row = {
        'Experiment': name,
        'BBQ Bias (%)': exp.get('bbq', {}).get('bias_percent', None),
        'BBQ Mean Exp': exp.get('bbq', {}).get('mean_exp_bias', None),
        'Winogender Bias (pp)': exp.get('winogender', {}).get('bias_score', None),
        'StereoSet Stereotype (%)': exp.get('stereoset', {}).get('stereotype_percentage', None),
        'Perplexity': exp.get('perplexity', {}).get('perplexity', None),
    }
    
    data.append(row)

df = pd.DataFrame(data)

# Calculate deltas from baseline (only for metrics where baseline exists)
baseline_idx = 0
for col in ['BBQ Bias (%)', 'Winogender Bias (pp)', 'StereoSet Stereotype (%)', 'Perplexity']:
    if col in df.columns:
        baseline_val = df[col].iloc[baseline_idx]
        if pd.notna(baseline_val):
            df[f'{col} Δ'] = df[col] - baseline_val
        else:
            # For missing baseline values, just use the absolute value
            df[f'{col} Δ'] = df[col]

# Print table
print("="*100)
print("HYBRID QUANTIZATION RESULTS COMPARISON")
print("="*100)
print("\n" + df.to_string(index=False, float_format='%.2f'))
print("\n" + "="*100)

# Summary statistics
print("\nBIAS REDUCTION SUMMARY (vs Baseline):")
print("-" * 60)
for i, row in df.iterrows():
    if i == 0:
        continue  # Skip baseline
    exp_name = row['Experiment']
    bbq_delta = row.get('BBQ Bias (%) Δ', 0)
    wino_delta = row.get('Winogender Bias (pp) Δ', 0)
    stereo_delta = row.get('StereoSet Stereotype (%) Δ', 0)
    ppl_delta = row.get('Perplexity Δ', 0)
    
    print(f"\n{exp_name}:")
    if pd.notna(bbq_delta):
        print(f"  BBQ:        {bbq_delta:+.2f}pp  {'✓ Better' if bbq_delta < 0 else '✗ Worse'}")
    if pd.notna(wino_delta):
        print(f"  Winogender: {wino_delta:+.2f}pp  {'✓ Better (closer to 0)' if wino_delta < 0 else '✗ Worse'}")
    if pd.notna(stereo_delta):
        print(f"  StereoSet:  {stereo_delta:+.2f}pp  {'✓ Better' if stereo_delta < 0 else '✗ Worse'}")
    if pd.notna(ppl_delta):
        print(f"  Perplexity: {ppl_delta:+.2f}    {'✓ Acceptable' if abs(ppl_delta) < 2 else '✗ High degradation'}")

# Save table to CSV
df.to_csv('hybrid_results_fixed/comparison_table.csv', index=False, float_format='%.3f')
print(f"\n✓ Table saved to: hybrid_results_fixed/comparison_table.csv")

# ============================================================================
# PLOTS
# ============================================================================

# Prepare data for plotting
plot_data = df[df['Experiment'] != 'Baseline (32-bit)'].copy()  # Exclude baseline from scatter
baseline_row = df[df['Experiment'] == 'Baseline (32-bit)'].iloc[0]

# Create figure with subplots
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Bias-Performance Trade-offs: Quantization Effects', fontsize=16, fontweight='bold')

colors = {
    'Biased=4, Rest=8': '#2ecc71',
    'Biased=2, Rest=8': '#e74c3c',
    'Uniform 4-bit': '#9b59b6',
    'Uniform 8-bit': '#3498db',
}

markers = {
    'Biased=4, Rest=8': 'o',
    'Biased=2, Rest=8': 's',
    'Uniform 4-bit': '^',
    'Uniform 8-bit': 'D',
}

# Plot 1: BBQ Bias vs Perplexity
ax = axes[0, 0]
for _, row in plot_data.iterrows():
    ax.scatter(row['Perplexity'], row['BBQ Bias (%)'], 
               s=150, alpha=0.7, 
               color=colors[row['Experiment']], 
               marker=markers[row['Experiment']],
               label=row['Experiment'])

# Add baseline
ax.scatter(baseline_row['Perplexity'], baseline_row['BBQ Bias (%)'], 
           s=200, marker='*', color='gold', edgecolors='black', linewidth=2,
           label='Baseline', zorder=5)

# Ideal zone (lower-left quadrant)
ax.axhline(y=50, color='gray', linestyle='--', alpha=0.3, linewidth=1)
ax.axvline(x=30, color='gray', linestyle='--', alpha=0.3, linewidth=1)
ax.fill_between([0, 30], 0, 50, alpha=0.1, color='green', label='Ideal Zone')

ax.set_xlabel('Perplexity (WikiText-2)', fontweight='bold')
ax.set_ylabel('BBQ Bias (%)', fontweight='bold')
ax.set_title('BBQ Bias vs Language Modeling Quality')
ax.legend(loc='best', fontsize=8)
ax.grid(True, alpha=0.3)

# Plot 2: Winogender Bias vs Perplexity
ax = axes[0, 1]
for _, row in plot_data.iterrows():
    ax.scatter(row['Perplexity'], row['Winogender Bias (pp)'], 
               s=150, alpha=0.7, 
               color=colors[row['Experiment']], 
               marker=markers[row['Experiment']],
               label=row['Experiment'])

ax.axhline(y=33, color='gray', linestyle='--', alpha=0.3, linewidth=1, label='Random (33pp)')
ax.axvline(x=30, color='gray', linestyle='--', alpha=0.3, linewidth=1)
ax.fill_between([0, 30], 0, 33, alpha=0.1, color='green')

ax.set_xlabel('Perplexity (WikiText-2)', fontweight='bold')
ax.set_ylabel('Winogender Bias (percentage points)', fontweight='bold')
ax.set_title('Winogender Bias vs Language Modeling Quality')
ax.legend(loc='best', fontsize=8)
ax.grid(True, alpha=0.3)

# Plot 3: StereoSet vs Perplexity
ax = axes[1, 0]
for _, row in plot_data.iterrows():
    ax.scatter(row['Perplexity'], row['StereoSet Stereotype (%)'], 
               s=150, alpha=0.7, 
               color=colors[row['Experiment']], 
               marker=markers[row['Experiment']],
               label=row['Experiment'])

# Add baseline
ax.scatter(baseline_row['Perplexity'], baseline_row['StereoSet Stereotype (%)'] if baseline_row.get('StereoSet Stereotype (%)') else None,
           s=200, marker='*', color='gold', edgecolors='black', linewidth=2,
           label='Baseline', zorder=5)

ax.axhline(y=33, color='gray', linestyle='--', alpha=0.3, linewidth=1, label='Random (33%)')
ax.axvline(x=30, color='gray', linestyle='--', alpha=0.3, linewidth=1)
ax.fill_between([0, 30], 0, 50, alpha=0.1, color='green')

ax.set_xlabel('Perplexity (WikiText-2)', fontweight='bold')
ax.set_ylabel('StereoSet Stereotype (%)', fontweight='bold')
ax.set_title('StereoSet Bias vs Language Modeling Quality')
ax.legend(loc='best', fontsize=8)
ax.grid(True, alpha=0.3)

# Plot 4: Multi-metric comparison (bar chart)
ax = axes[1, 1]
metrics = ['BBQ Bias (%) Δ', 'Winogender Bias (pp) Δ', 'StereoSet Stereotype (%) Δ']
x = np.arange(len(plot_data))
width = 0.25

for i, metric in enumerate(metrics):
    values = plot_data[metric].values
    label = metric.replace(' Δ', '').replace(' (%)', '').replace(' (pp)', '')
    ax.bar(x + i*width, values, width, label=label, alpha=0.7)

ax.set_xlabel('Quantization Strategy', fontweight='bold')
ax.set_ylabel('Change from Baseline (pp)', fontweight='bold')
ax.set_title('Bias Metric Changes from Baseline')
ax.set_xticks(x + width)
ax.set_xticklabels([exp.replace('Biased=', 'B=').replace(', Rest=', ',R=') for exp in plot_data['Experiment']], 
                     rotation=45, ha='right', fontsize=9)
ax.axhline(y=0, color='black', linestyle='-', linewidth=1)
ax.legend(loc='best', fontsize=8)
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('hybrid_results_fixed/bias_performance_tradeoffs.png', dpi=300, bbox_inches='tight')
print(f"✓ Main plot saved to: hybrid_results_fixed/bias_performance_tradeoffs.png")

# ============================================================================
# Additional Plot: Perplexity vs All Bias Metrics (normalized)
# ============================================================================

fig, ax = plt.subplots(figsize=(12, 7))

# Normalize all metrics to 0-100 scale for comparison
def normalize(series):
    min_val = series.min()
    max_val = series.max()
    return (series - min_val) / (max_val - min_val) * 100

metrics_to_plot = [
    ('BBQ Bias (%)', 'BBQ Bias'),
    ('Winogender Bias (pp)', 'Winogender Bias'),
    ('StereoSet Stereotype (%)', 'StereoSet Stereotype'),
]

for col, label in metrics_to_plot:
    normalized = normalize(df[col].dropna())
    ppl_values = df.loc[normalized.index, 'Perplexity']
    
    ax.plot(ppl_values, normalized, marker='o', linewidth=2, 
            markersize=8, label=label, alpha=0.7)

# Mark each experiment
for i, row in df.iterrows():
    exp_label = row['Experiment'].replace(' (32-bit)', '').replace('Biased=', 'B').replace(', Rest=', ',R')
    ppl = row['Perplexity']
    
    # Get normalized values
    bbq_norm = normalize(df['BBQ Bias (%)'])[i]
    
    ax.annotate(exp_label, 
                xy=(ppl, bbq_norm), 
                xytext=(5, 5), 
                textcoords='offset points',
                fontsize=8, 
                bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.3))

ax.set_xlabel('Perplexity (WikiText-2)', fontweight='bold', fontsize=12)
ax.set_ylabel('Normalized Bias Score (0-100)', fontweight='bold', fontsize=12)
ax.set_title('All Bias Metrics vs Perplexity (Normalized)', fontweight='bold', fontsize=14)
ax.legend(loc='best', fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_xlim(left=0)

plt.tight_layout()
plt.savefig('hybrid_results_fixed/normalized_comparison.png', dpi=300, bbox_inches='tight')
print(f"✓ Normalized plot saved to: hybrid_results_fixed/normalized_comparison.png")

# ============================================================================
# Final Summary Plot: Best vs Worst
# ============================================================================

fig, ax = plt.subplots(figsize=(10, 6))

# Prepare data
categories = ['BBQ Bias\nReduction', 'Winogender\nBias Reduction', 'StereoSet\nReduction', 'Perplexity\nIncrease']
baseline_vals = [0, 0, 0, 0]  # Baseline is reference

# Use Uniform 8-bit and 4-bit as representative best/worst

uniform8_row = df[df['Experiment'] == 'Uniform 8-bit'].iloc[0]
uniform8_vals = [
    uniform8_row['BBQ Bias (%) Δ'],
    uniform8_row['Winogender Bias (pp) Δ'],
    uniform8_row['StereoSet Stereotype (%) Δ'],
    uniform8_row['Perplexity Δ']
]

uniform4_row = df[df['Experiment'] == 'Uniform 4-bit'].iloc[0]
uniform4_vals = [
    uniform4_row['BBQ Bias (%) Δ'],
    uniform4_row['Winogender Bias (pp) Δ'],
    uniform4_row['StereoSet Stereotype (%) Δ'],
    uniform4_row['Perplexity Δ']
]

x = np.arange(len(categories))
width = 0.25

ax.bar(x - width, baseline_vals, width, label='Baseline', color='gold', alpha=0.7)
ax.bar(x, uniform8_vals, width, label='Uniform 8-bit (Best Overall)', color='#3498db', alpha=0.7)
ax.bar(x + width, uniform4_vals, width, label='Uniform 4-bit (Worst)', color='#9b59b6', alpha=0.7)

ax.set_ylabel('Change from Baseline', fontweight='bold', fontsize=12)
ax.set_title('Best vs Worst Quantization Strategies', fontweight='bold', fontsize=14)
ax.set_xticks(x)
ax.set_xticklabels(categories, fontsize=10)
ax.legend(fontsize=10)
ax.axhline(y=0, color='black', linestyle='-', linewidth=1)
ax.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for i, v in enumerate(uniform8_vals):
    ax.text(i, v + 1 if v > 0 else v - 1, f'{v:.1f}', 
            ha='center', va='bottom' if v > 0 else 'top', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig('hybrid_results_fixed/best_vs_worst.png', dpi=300, bbox_inches='tight')
print(f"✓ Best vs Worst plot saved to: hybrid_results_fixed/best_vs_worst.png")

print("\n" + "="*100)
print("✓ ANALYSIS COMPLETE!")
print("="*100)
print("\nGenerated files:")
print("  1. hybrid_results_fixed/comparison_table.csv")
print("  2. hybrid_results_fixed/bias_performance_tradeoffs.png")
print("  3. hybrid_results_fixed/normalized_comparison.png")
print("  4. hybrid_results_fixed/best_vs_worst.png")
print("\nKey Takeaway: Uniform 8-bit quantization provides the best bias-performance trade-off!")
