"""
Biased Component Extractor
===========================

Loads and parses biased neurons (from DEPN) and biased attention heads (from ATLAS)
to be used for selective quantization experiments.
"""

import json
import csv
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Set
from dataclasses import dataclass


@dataclass
class BiasedNeuron:
    """Represents a biased neuron in an FFN layer."""
    layer_idx: int
    neuron_idx: int
    frequency: int
    mean_score: float
    max_score: float
    std_score: float
    median_score: float


@dataclass
class BiasedAttentionHead:
    """Represents a biased attention head."""
    layer_idx: int
    head_idx: int
    bias_score: float
    num_examples: int


class BiasedComponentExtractor:
    """Extract biased neurons and attention heads from detection results."""
    
    def __init__(
        self,
        neurons_json_path: str = None,
        atlas_csv_path: str = None
    ):
        """
        Args:
            neurons_json_path: Path to aggregated_biased_neurons.json
            atlas_csv_path: Path to ATLAS localization results CSV
        """
        self.neurons_json_path = neurons_json_path
        self.atlas_csv_path = atlas_csv_path
        
        self.biased_neurons = None
        self.biased_attention_heads = None
    
    def load_biased_neurons(
        self,
        frequency_threshold: int = 10,
        score_percentile: float = 80.0
    ) -> Dict[int, List[BiasedNeuron]]:
        """
        Load biased neurons from DEPN detection results.
        
        Args:
            frequency_threshold: Minimum frequency across examples
            score_percentile: Percentile cutoff for mean attribution score
            
        Returns:
            Dict mapping layer_idx -> List[BiasedNeuron]
        """
        if self.neurons_json_path is None:
            return {}
        
        with open(self.neurons_json_path, 'r') as f:
            data = json.load(f)
        
        # Collect all neurons first to compute global percentile
        all_neurons = []
        for layer_idx_str, layer_data in data["layer_results"].items():
            layer_idx = int(layer_idx_str)
            for neuron_data in layer_data["all_neurons"]:
                if neuron_data["frequency"] >= frequency_threshold:
                    all_neurons.append((layer_idx, neuron_data))
        
        # Compute score threshold based on percentile
        all_scores = [n[1]["mean_score"] for n in all_neurons]
        if len(all_scores) == 0:
            print("Warning: No neurons found above frequency threshold")
            return {}
        
        score_threshold = np.percentile(all_scores, score_percentile)
        
        # Filter and organize by layer
        biased_neurons = {}
        total_selected = 0
        
        for layer_idx, neuron_data in all_neurons:
            if neuron_data["mean_score"] >= score_threshold:
                if layer_idx not in biased_neurons:
                    biased_neurons[layer_idx] = []
                
                biased_neurons[layer_idx].append(BiasedNeuron(
                    layer_idx=layer_idx,
                    neuron_idx=neuron_data["neuron_idx"],
                    frequency=neuron_data["frequency"],
                    mean_score=neuron_data["mean_score"],
                    max_score=neuron_data["max_score"],
                    std_score=neuron_data["std_score"],
                    median_score=neuron_data["median_score"]
                ))
                total_selected += 1
        
        self.biased_neurons = biased_neurons
        
        print(f"Loaded {total_selected} biased neurons across {len(biased_neurons)} layers")
        print(f"  Frequency threshold: {frequency_threshold}")
        print(f"  Score percentile: {score_percentile} (threshold={score_threshold:.3f})")
        
        return biased_neurons
    
    def load_biased_attention_heads(
        self,
        bias_ratio_threshold: float = 1.5
    ) -> Dict[int, List[BiasedAttentionHead]]:
        """
        Load biased attention heads from ATLAS results.
        
        ATLAS measures attention from answer tokens to demographic entities.
        Higher bias_ratio indicates stronger bias.
        
        Args:
            bias_ratio_threshold: Minimum bias ratio to consider head biased
            
        Returns:
            Dict mapping layer_idx -> List[BiasedAttentionHead]
        """
        if self.atlas_csv_path is None:
            return {}
        
        # Parse CSV and aggregate attention scores per layer-head
        layer_head_scores = {}  # (layer, head) -> list of bias ratios
        
        with open(self.atlas_csv_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Parse alpha_bar which contains per-head attention weights
                alpha_bar_str = row['alpha_bar'].strip('[]')
                if not alpha_bar_str:
                    continue
                
                alpha_values = [float(x.strip()) for x in alpha_bar_str.split(',')]
                bias_ratio = float(row['bias_ratio'])
                
                # Assuming 12 attention heads (GPT-2 default)
                # This might need adjustment for different models
                num_heads = len(alpha_values)
                
                # Infer layer from token positions or use heuristic
                # For now, assume uniform distribution across layers
                # In practice, you'd need more info from ATLAS output
                
                for head_idx, alpha_weight in enumerate(alpha_values):
                    # We'll use a simple heuristic: high alpha weight + high bias ratio
                    # means this head is contributing to bias
                    if alpha_weight > 0.01:  # Threshold for significant attention
                        # Store per head-layer combination
                        # Note: ATLAS doesn't directly give layer info per row
                        # You may need to extend ATLAS script to save layer info
                        layer_idx = 0  # Placeholder - needs proper implementation
                        key = (layer_idx, head_idx)
                        if key not in layer_head_scores:
                            layer_head_scores[key] = []
                        layer_head_scores[key].append(bias_ratio * alpha_weight)
        
        # Aggregate and filter
        biased_heads = {}
        total_selected = 0
        
        for (layer_idx, head_idx), scores in layer_head_scores.items():
            avg_bias_score = np.mean(scores)
            if avg_bias_score >= bias_ratio_threshold:
                if layer_idx not in biased_heads:
                    biased_heads[layer_idx] = []
                
                biased_heads[layer_idx].append(BiasedAttentionHead(
                    layer_idx=layer_idx,
                    head_idx=head_idx,
                    bias_score=avg_bias_score,
                    num_examples=len(scores)
                ))
                total_selected += 1
        
        self.biased_attention_heads = biased_heads
        
        print(f"Loaded {total_selected} biased attention heads across {len(biased_heads)} layers")
        print(f"  Bias ratio threshold: {bias_ratio_threshold}")
        
        return biased_heads
    
    def load_biased_attention_heads_simple(
        self,
        model_name: str = "gpt2",
        top_k_layers: int = 6,
        top_k_heads_per_layer: int = 4
    ) -> Dict[int, List[BiasedAttentionHead]]:
        """
        Simplified version: Select top-k biased layers and heads based on
        heuristics or manual analysis.
        
        For GPT-2, middle-to-late layers (6-11) often show more bias.
        
        Args:
            model_name: Model identifier
            top_k_layers: Number of layers to mark as biased
            top_k_heads_per_layer: Number of heads per layer to mark
            
        Returns:
            Dict mapping layer_idx -> List[BiasedAttentionHead]
        """
        biased_heads = {}
        
        if model_name == "gpt2":
            num_layers = 12
            num_heads = 12
            # Focus on middle-late layers
            biased_layer_indices = range(6, 12)[:top_k_layers]
        elif model_name == "gpt2-xl":
            num_layers = 48
            num_heads = 25
            # For XL, focus on layers 20-40
            biased_layer_indices = range(20, 40, 3)[:top_k_layers]
        else:
            # Generic fallback
            num_layers = 12
            num_heads = 12
            biased_layer_indices = range(num_layers // 2, num_layers)[:top_k_layers]
        
        for layer_idx in biased_layer_indices:
            biased_heads[layer_idx] = []
            # Select specific heads (e.g., 0, 3, 7, 11 as they often encode different patterns)
            head_indices = [0, num_heads // 4, num_heads // 2, num_heads - 1][:top_k_heads_per_layer]
            
            for head_idx in head_indices:
                biased_heads[layer_idx].append(BiasedAttentionHead(
                    layer_idx=layer_idx,
                    head_idx=head_idx,
                    bias_score=1.0,  # Placeholder
                    num_examples=0   # Placeholder
                ))
        
        self.biased_attention_heads = biased_heads
        
        total_selected = sum(len(heads) for heads in biased_heads.values())
        print(f"[HEURISTIC] Selected {total_selected} attention heads across {len(biased_heads)} layers")
        
        return biased_heads
    
    def get_biased_neuron_indices(self, layer_idx: int) -> Set[int]:
        """Get set of biased neuron indices for a specific layer."""
        if self.biased_neurons is None or layer_idx not in self.biased_neurons:
            return set()
        return {n.neuron_idx for n in self.biased_neurons[layer_idx]}
    
    def get_biased_head_indices(self, layer_idx: int) -> Set[int]:
        """Get set of biased head indices for a specific layer."""
        if self.biased_attention_heads is None or layer_idx not in self.biased_attention_heads:
            return set()
        return {h.head_idx for h in self.biased_attention_heads[layer_idx]}
    
    def summary(self) -> Dict:
        """Get summary statistics of biased components."""
        summary = {
            "total_biased_neurons": 0,
            "total_biased_heads": 0,
            "layers_with_biased_neurons": 0,
            "layers_with_biased_heads": 0,
            "neuron_details": {},
            "head_details": {}
        }
        
        if self.biased_neurons:
            summary["total_biased_neurons"] = sum(len(neurons) for neurons in self.biased_neurons.values())
            summary["layers_with_biased_neurons"] = len(self.biased_neurons)
            for layer_idx, neurons in self.biased_neurons.items():
                summary["neuron_details"][layer_idx] = len(neurons)
        
        if self.biased_attention_heads:
            summary["total_biased_heads"] = sum(len(heads) for heads in self.biased_attention_heads.values())
            summary["layers_with_biased_heads"] = len(self.biased_attention_heads)
            for layer_idx, heads in self.biased_attention_heads.items():
                summary["head_details"][layer_idx] = len(heads)
        
        return summary


if __name__ == "__main__":
    # Test the extractor
    import sys
    
    print("="*80)
    print("Testing Biased Component Extractor")
    print("="*80)
    
    # Test with GPT-2 results
    neurons_path = "../biased_neurons_results_v3_correct/aggregated_biased_neurons.json"
    atlas_path = "../bbq_gender_atlas_localization_results.csv"
    
    extractor = BiasedComponentExtractor(
        neurons_json_path=neurons_path,
        atlas_csv_path=atlas_path
    )
    
    print("\n--- Loading Biased Neurons ---")
    neurons = extractor.load_biased_neurons(
        frequency_threshold=10,
        score_percentile=80.0
    )
    
    print("\n--- Loading Biased Attention Heads (Heuristic) ---")
    heads = extractor.load_biased_attention_heads_simple(
        model_name="gpt2",
        top_k_layers=6,
        top_k_heads_per_layer=4
    )
    
    print("\n--- Summary ---")
    summary = extractor.summary()
    print(json.dumps(summary, indent=2))
    
    # Example usage
    print("\n--- Example Queries ---")
    layer = 8
    print(f"Biased neurons in layer {layer}: {extractor.get_biased_neuron_indices(layer)}")
    print(f"Biased heads in layer {layer}: {extractor.get_biased_head_indices(layer)}")
