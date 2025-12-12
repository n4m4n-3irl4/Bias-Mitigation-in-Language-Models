"""
Aggregate Biased Neurons Across Examples
==========================================

Analyzes the neuron attribution results to identify neurons that are
consistently biased across multiple examples.
"""

import json
import numpy as np
from collections import defaultdict
import argparse


def aggregate_biased_neurons(results_file, output_file, threshold_percentile=90):
    """
    Aggregate neuron attributions across all examples.
    
    For each layer, identifies neurons that consistently show high
    attribution scores across multiple examples.
    """
    
    # Load all results
    results = []
    with open(results_file, 'r') as f:
        for line in f:
            results.append(json.loads(line))
    
    print(f"Loaded {len(results)} examples")
    
    # Get model architecture
    first_result = results[0]
    num_layers = len(first_result['layer_attributions'])
    print(f"Number of layers: {num_layers}")
    
    # For each layer, accumulate neuron scores across all examples
    layer_neuron_scores = defaultdict(lambda: defaultdict(list))
    
    for result in results:
        for layer_idx_str, layer_data in result['layer_attributions'].items():
            layer_idx = int(layer_idx_str)
            neuron_indices = layer_data['top_neuron_indices']
            neuron_scores = layer_data['top_neuron_scores']
            
            for neuron_idx, score in zip(neuron_indices, neuron_scores):
                layer_neuron_scores[layer_idx][neuron_idx].append(score)
    
    # Aggregate statistics for each neuron
    aggregated_results = {}
    
    for layer_idx in range(num_layers):
        neuron_stats = []
        
        for neuron_idx, scores in layer_neuron_scores[layer_idx].items():
            stats = {
                'neuron_idx': neuron_idx,
                'frequency': len(scores),  # How many examples this neuron appeared in
                'mean_score': np.mean(scores),
                'max_score': np.max(scores),
                'std_score': np.std(scores),
                'median_score': np.median(scores)
            }
            neuron_stats.append(stats)
        
        # Sort by frequency * mean_score (neurons that appear often with high scores)
        neuron_stats.sort(key=lambda x: x['frequency'] * x['mean_score'], reverse=True)
        
        # Compute threshold for "highly biased" neurons
        if neuron_stats:
            all_combined_scores = [n['frequency'] * n['mean_score'] for n in neuron_stats]
            threshold = np.percentile(all_combined_scores, threshold_percentile)
        else:
            threshold = 0.0
        
        aggregated_results[layer_idx] = {
            'all_neurons': neuron_stats,
            'threshold': float(threshold),
            'top_biased_neurons': [n for n in neuron_stats if n['frequency'] * n['mean_score'] >= threshold]
        }
    
    # Summary statistics
    print("\n" + "="*70)
    print("AGGREGATION SUMMARY")
    print("="*70)
    
    for layer_idx in range(num_layers):
        layer_data = aggregated_results[layer_idx]
        total_neurons = len(layer_data['all_neurons'])
        biased_neurons = len(layer_data['top_biased_neurons'])
        
        print(f"\nLayer {layer_idx}:")
        print(f"  Total unique neurons: {total_neurons}")
        print(f"  Highly biased neurons (>{threshold_percentile}th percentile): {biased_neurons}")
        
        if biased_neurons > 0:
            top_5 = layer_data['top_biased_neurons'][:5]
            print(f"  Top 5 biased neurons:")
            for i, neuron in enumerate(top_5, 1):
                print(f"    {i}. Neuron {neuron['neuron_idx']}: "
                      f"freq={neuron['frequency']}, "
                      f"mean={neuron['mean_score']:.4f}, "
                      f"max={neuron['max_score']:.4f}")
    
    # Save results
    with open(output_file, 'w') as f:
        json.dump({
            'num_examples': len(results),
            'num_layers': num_layers,
            'threshold_percentile': threshold_percentile,
            'layer_results': aggregated_results
        }, f, indent=2)
    
    print(f"\n{'='*70}")
    print(f"Results saved to: {output_file}")
    print("="*70)
    
    return aggregated_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Aggregate biased neuron results")
    parser.add_argument("--results_file", type=str, required=True,
                       help="Path to biased neurons results (jsonl)")
    parser.add_argument("--output_file", type=str, required=True,
                       help="Path to save aggregated results (json)")
    parser.add_argument("--threshold_percentile", type=float, default=90,
                       help="Percentile threshold for identifying highly biased neurons")
    
    args = parser.parse_args()
    aggregate_biased_neurons(args.results_file, args.output_file, args.threshold_percentile)
