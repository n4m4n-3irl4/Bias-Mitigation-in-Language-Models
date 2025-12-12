"""
Visualize Aggregated Biased Neurons
====================================

Creates visualizations of the most biased neurons across layers.
"""

import json
import matplotlib.pyplot as plt
import numpy as np
import argparse


def visualize_biased_neurons(aggregated_file, output_prefix):
    """Create visualizations of aggregated biased neuron results."""
    
    # Load aggregated results
    with open(aggregated_file, 'r') as f:
        data = json.load(f)
    
    num_layers = data['num_layers']
    layer_results = data['layer_results']
    
    # Extract statistics per layer
    layers = list(range(num_layers))
    mean_attributions = []
    max_attributions = []
    num_biased_neurons = []
    top_neuron_scores = []
    
    for layer_idx in layers:
        layer_data = layer_results[str(layer_idx)]
        biased_neurons = layer_data['top_biased_neurons']
        
        if biased_neurons:
            # Top neuron's mean score
            top_neuron_scores.append(biased_neurons[0]['mean_score'])
            # Average mean score across all biased neurons
            mean_attributions.append(np.mean([n['mean_score'] for n in biased_neurons]))
            # Max score among biased neurons
            max_attributions.append(max([n['max_score'] for n in biased_neurons]))
        else:
            top_neuron_scores.append(0)
            mean_attributions.append(0)
            max_attributions.append(0)
        
        num_biased_neurons.append(len(biased_neurons))
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Biased Neurons Analysis Across Layers (GPT-2)', fontsize=16, fontweight='bold')
    
    # Plot 1: Number of highly biased neurons per layer
    axes[0, 0].bar(layers, num_biased_neurons, color='skyblue', edgecolor='navy', alpha=0.7)
    axes[0, 0].set_xlabel('Layer', fontweight='bold')
    axes[0, 0].set_ylabel('Number of Highly Biased Neurons', fontweight='bold')
    axes[0, 0].set_title('Highly Biased Neurons per Layer (>90th percentile)')
    axes[0, 0].grid(axis='y', alpha=0.3)
    axes[0, 0].set_xticks(layers)
    
    # Plot 2: Top neuron mean attribution score per layer
    axes[0, 1].plot(layers, top_neuron_scores, marker='o', linewidth=2, 
                    markersize=8, color='red', label='Top Neuron Mean Score')
    axes[0, 1].fill_between(layers, top_neuron_scores, alpha=0.3, color='red')
    axes[0, 1].set_xlabel('Layer', fontweight='bold')
    axes[0, 1].set_ylabel('Mean Attribution Score', fontweight='bold')
    axes[0, 1].set_title('Top Biased Neuron Score per Layer')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_xticks(layers)
    axes[0, 1].legend()
    
    # Plot 3: Average and max attribution scores per layer
    axes[1, 0].plot(layers, mean_attributions, marker='s', linewidth=2,
                    markersize=6, color='green', label='Average Mean Score')
    axes[1, 0].plot(layers, max_attributions, marker='^', linewidth=2,
                    markersize=6, color='orange', label='Max Score')
    axes[1, 0].set_xlabel('Layer', fontweight='bold')
    axes[1, 0].set_ylabel('Attribution Score', fontweight='bold')
    axes[1, 0].set_title('Attribution Scores Across Layers')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_xticks(layers)
    axes[1, 0].legend()
    
    # Plot 4: Heatmap of top 10 neurons per layer
    top_neurons_matrix = []
    for layer_idx in layers:
        layer_data = layer_results[str(layer_idx)]
        biased_neurons = layer_data['top_biased_neurons'][:10]  # Top 10
        scores = [n['mean_score'] for n in biased_neurons]
        # Pad with zeros if less than 10 neurons
        scores += [0] * (10 - len(scores))
        top_neurons_matrix.append(scores)
    
    top_neurons_matrix = np.array(top_neurons_matrix).T
    im = axes[1, 1].imshow(top_neurons_matrix, aspect='auto', cmap='YlOrRd')
    axes[1, 1].set_xlabel('Layer', fontweight='bold')
    axes[1, 1].set_ylabel('Top-K Neuron Rank', fontweight='bold')
    axes[1, 1].set_title('Mean Attribution Scores (Top 10 Neurons per Layer)')
    axes[1, 1].set_xticks(layers)
    axes[1, 1].set_yticks(range(10))
    axes[1, 1].set_yticklabels(range(1, 11))
    plt.colorbar(im, ax=axes[1, 1], label='Mean Attribution Score')
    
    plt.tight_layout()
    plt.savefig(f'{output_prefix}_analysis.png', dpi=300, bbox_inches='tight')
    print(f"Visualization saved to: {output_prefix}_analysis.png")
    
    # Create a detailed table for the top neurons
    print("\n" + "="*80)
    print("TOP 5 BIASED NEURONS PER LAYER")
    print("="*80)
    
    for layer_idx in layers:
        layer_data = layer_results[str(layer_idx)]
        biased_neurons = layer_data['top_biased_neurons'][:5]
        
        if biased_neurons:
            print(f"\nLayer {layer_idx}:")
            print(f"{'Rank':<6} {'Neuron':<10} {'Frequency':<12} {'Mean Score':<12} {'Max Score':<12}")
            print("-" * 60)
            for rank, neuron in enumerate(biased_neurons, 1):
                print(f"{rank:<6} {neuron['neuron_idx']:<10} {neuron['frequency']:<12} "
                      f"{neuron['mean_score']:<12.4f} {neuron['max_score']:<12.4f}")
    
    print("\n" + "="*80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize aggregated biased neuron results")
    parser.add_argument("--aggregated_file", type=str, required=True,
                       help="Path to aggregated biased neurons JSON file")
    parser.add_argument("--output_prefix", type=str, required=True,
                       help="Prefix for output visualization files")
    
    args = parser.parse_args()
    visualize_biased_neurons(args.aggregated_file, args.output_prefix)
