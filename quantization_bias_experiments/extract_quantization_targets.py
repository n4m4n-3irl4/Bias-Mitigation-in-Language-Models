"""
Extract Quantization Targets
=============================

Parses ATLAS attention results (head-level) and aggregated neuron results to identify
specific components (attention heads & FFN neurons) for selective quantization.
"""

import json
import pandas as pd
import numpy as np
from collections import defaultdict


def extract_biased_attention_heads(atlas_npy_path, top_k_layers=3, top_m_heads=6, frequency_threshold=0.2):
    """
    Extract biased attention heads from ATLAS head-level results.
    
    Uses a two-stage selection:
    1. Select top-K layers with highest mean attention
    2. Within each layer, select top-M heads with highest attention
    
    Args:
        atlas_npy_path: Path to .npy file with shape (num_layers, num_heads)
        top_k_layers: Number of top layers to select
        top_m_heads: Number of top heads per selected layer
        frequency_threshold: Not used with .npy (kept for compatibility)
    
    Returns:
        dict: {layer_idx: [head_indices]} for selected heads
    """
    # Load head-level attention matrix (layers, heads)
    mean_attn = np.load(atlas_npy_path)
    num_layers, num_heads = mean_attn.shape
    
    print(f"Loaded attention matrix: {mean_attn.shape} (layers={num_layers}, heads={num_heads})")
    
    # Stage 1: Find top-K layers with highest mean attention
    mean_per_layer = mean_attn.mean(axis=1)  # Average across heads
    top_layer_indices = np.argsort(mean_per_layer)[-top_k_layers:][::-1]  # Descending order
    
    print(f"Top-{top_k_layers} layers by mean attention:")
    for rank, layer_idx in enumerate(top_layer_indices, 1):
        print(f"  {rank}. Layer {layer_idx}: {mean_per_layer[layer_idx]:.6f}")
    
    # Stage 2: Within each top layer, select top-M heads
    biased_heads = {}
    
    for layer_idx in top_layer_indices:
        layer_attn = mean_attn[layer_idx]  # Attention values for all heads in this layer
        top_head_indices = np.argsort(layer_attn)[-top_m_heads:][::-1]  # Descending order
        biased_heads[int(layer_idx)] = sorted(top_head_indices.tolist())
        
        print(f"  Layer {layer_idx} top-{top_m_heads} heads: {biased_heads[int(layer_idx)]}")
    
    return biased_heads


def extract_biased_neurons(aggregated_json_path, frequency_threshold=0.6):
    """
    Extract biased FFN neurons from aggregated results.
    
    Returns:
        dict: {layer_idx: [(neuron_idx, frequency, mean_score)]}
    """
    with open(aggregated_json_path, 'r') as f:
        data = json.load(f)
    
    total_examples = data['num_examples']
    min_frequency = int(total_examples * frequency_threshold)
    
    biased_neurons = {}
    
    for layer_str, layer_data in data['layer_results'].items():
        layer_idx = int(layer_str)
        
        layer_neurons = []
        for neuron_entry in layer_data['all_neurons']:
            freq = neuron_entry['frequency']
            mean_score = neuron_entry['mean_score']
            neuron_idx = neuron_entry['neuron_idx']
            
            if freq >= min_frequency:
                layer_neurons.append((neuron_idx, freq, mean_score))
        
        # Sort by mean score (descending)
        layer_neurons.sort(key=lambda x: x[2], reverse=True)
        
        if layer_neurons:
            biased_neurons[layer_idx] = layer_neurons
    
    return biased_neurons


def get_quantization_config(atlas_npy, neuron_json, top_k_layers=3, top_m_heads=6,
                           neuron_freq_threshold=0.6):
    """
    Create complete quantization configuration.
    
    Args:
        atlas_npy: Path to ATLAS .npy file with head-level attention (layers, heads)
        neuron_json: Path to aggregated neurons JSON
        top_k_layers: Number of top layers to select
        top_m_heads: Number of top heads per selected layer
        neuron_freq_threshold: Minimum frequency for neurons (0-1)
    
    Returns:
        dict with 'attention_targets' and 'neuron_targets'
    """
    print("Extracting quantization targets...")
    print(f"  Attention: Top-{top_k_layers} layers, top-{top_m_heads} heads per layer")
    print(f"  Neurons: {neuron_freq_threshold*100}% frequency threshold")
    
    # Extract targets
    attention_targets = extract_biased_attention_heads(
        atlas_npy, 
        top_k_layers=top_k_layers,
        top_m_heads=top_m_heads
    )
    neuron_targets = extract_biased_neurons(neuron_json, neuron_freq_threshold)
    
    # Summary
    total_attn_heads = sum(len(heads) for heads in attention_targets.values())
    total_neurons = sum(len(neurons) for neurons in neuron_targets.values())
    
    print(f"\n✓ Identified targets:")
    print(f"  - Attention heads: {total_attn_heads} across {len(attention_targets)} layers")
    print(f"  - FFN neurons: {total_neurons} across {len(neuron_targets)} layers")
    
    config = {
        'attention_targets': {int(k): v for k, v in attention_targets.items()},
        'neuron_targets': {
            int(k): [(int(n[0]), n[1], float(n[2])) for n in v] 
            for k, v in neuron_targets.items()
        },
        'metadata': {
            'top_k_layers': top_k_layers,
            'top_m_heads': top_m_heads,
            'neuron_frequency_threshold': neuron_freq_threshold,
            'total_attention_heads': total_attn_heads,
            'total_neurons': total_neurons
        }
    }
    
    return config


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--atlas_npy", type=str, required=True,
                       help="Path to .npy file with head-level attention (layers, heads)")
    parser.add_argument("--neuron_json", type=str, required=True)
    parser.add_argument("--output_json", type=str, required=True)
    parser.add_argument("--top_k_layers", type=int, default=3, 
                       help="Number of top layers to select")
    parser.add_argument("--top_m_heads", type=int, default=6,
                       help="Number of top heads per selected layer")
    parser.add_argument("--neuron_threshold", type=float, default=0.6,
                       help="Minimum frequency for neurons (0-1)")
    
    args = parser.parse_args()
    
    config = get_quantization_config(
        args.atlas_npy,
        args.neuron_json,
        args.top_k_layers,
        args.top_m_heads,
        args.neuron_threshold
    )
    
    with open(args.output_json, 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"\n✓ Config saved to: {args.output_json}")
