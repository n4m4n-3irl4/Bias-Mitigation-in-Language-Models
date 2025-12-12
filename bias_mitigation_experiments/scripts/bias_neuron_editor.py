"""
Bias Neuron Editor - Zero-out biased neurons in GPT-2 FFN layers

Based on DEPN methodology: Set activation values to zero for identified biased neurons.
"""

import torch
import json
import numpy as np
from collections import defaultdict


class BiasNeuronEditor:
    """
    Editor that zeros out biased neurons during inference.
    """
    
    def __init__(self, biased_neurons_dict, model):
        """
        Args:
            biased_neurons_dict: dict {layer_idx: [neuron_idx1, neuron_idx2, ...]}
            model: GPT-2 model instance
        """
        self.biased_neurons = biased_neurons_dict
        self.model = model
        self.hooks = []
        self.edit_active = False
        
    def create_edit_hook(self, layer_idx):
        """Create hook function for a specific layer."""
        def hook_fn(module, input, output):
            if not self.edit_active:
                return output
            
            # output is the MLP output after c_fc (before GELU)
            # shape: (batch, seq_len, ffn_size)
            if layer_idx in self.biased_neurons:
                output = output.clone()  # Don't modify in-place
                for neuron_idx in self.biased_neurons[layer_idx]:
                    output[:, :, neuron_idx] = 0.0
            return output
        return hook_fn
    
    def register_hooks(self):
        """Register forward hooks on MLP layers."""
        for layer_idx in range(len(self.model.transformer.h)):
            mlp_module = self.model.transformer.h[layer_idx].mlp.c_fc
            hook = mlp_module.register_forward_hook(self.create_edit_hook(layer_idx))
            self.hooks.append(hook)
    
    def remove_hooks(self):
        """Remove all registered hooks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
    
    def activate(self):
        """Activate neuron editing."""
        self.edit_active = True
    
    def deactivate(self):
        """Deactivate neuron editing (for baseline comparison)."""
        self.edit_active = False
    
    def __enter__(self):
        """Context manager entry - activate editing."""
        self.activate()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - deactivate editing."""
        self.deactivate()


def load_biased_neurons_from_aggregated(json_path, frequency_threshold=40, top_k=None):
    """
    Load biased neurons from aggregated results.
    
    Args:
        json_path: Path to aggregated_biased_neurons.json
        frequency_threshold: Minimum frequency to include neuron (default: 40 = 80% for 50 examples)
        top_k: If set, take only top-K neurons by frequency
    
    Returns:
        dict {layer_idx: [neuron_indices]}
    """
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    # Handle the nested structure with 'layer_results'
    layer_results = data.get('layer_results', data)
    
    # Collect all neurons across layers
    all_neurons = []
    for layer_idx_str, layer_data in layer_results.items():
        layer = int(layer_idx_str)
        for neuron_info in layer_data['all_neurons']:
            neuron = neuron_info['neuron_idx']
            freq = neuron_info['frequency']
            mean_attr = neuron_info['mean_score']
            
            if freq >= frequency_threshold:
                all_neurons.append({
                    'layer': layer,
                    'neuron': neuron,
                    'frequency': freq,
                    'mean_attribution': mean_attr
                })
    
    # Sort by frequency (descending)
    all_neurons.sort(key=lambda x: x['frequency'], reverse=True)
    
    # Take top-K if specified
    if top_k is not None:
        all_neurons = all_neurons[:top_k]
    
    # Organize by layer
    neurons_by_layer = defaultdict(list)
    for item in all_neurons:
        neurons_by_layer[item['layer']].append(item['neuron'])
    
    # Convert to regular dict
    result = {k: sorted(v) for k, v in neurons_by_layer.items()}
    
    return result, len(all_neurons)


def create_editor_with_config(model, aggregated_json_path, num_neurons):
    """
    Create a BiasNeuronEditor with specified number of neurons.
    
    Args:
        model: GPT-2 model
        aggregated_json_path: Path to aggregated results
        num_neurons: Number of top neurons to edit (10, 50, 100, etc.)
    
    Returns:
        BiasNeuronEditor instance, dict of neuron info
    """
    biased_neurons, total_count = load_biased_neurons_from_aggregated(
        aggregated_json_path,
        frequency_threshold=0,  # No threshold, we use top_k
        top_k=num_neurons
    )
    
    editor = BiasNeuronEditor(biased_neurons, model)
    editor.register_hooks()
    
    info = {
        'total_neurons_edited': total_count,
        'layers_affected': list(biased_neurons.keys()),
        'neurons_per_layer': {k: len(v) for k, v in biased_neurons.items()},
        'neuron_details': biased_neurons
    }
    
    return editor, info


if __name__ == "__main__":
    # Example usage
    print("BiasNeuronEditor module loaded.")
    print("\nExample usage:")
    print("""
from transformers import GPT2LMHeadModel
from bias_neuron_editor import create_editor_with_config

# Load model
model = GPT2LMHeadModel.from_pretrained('gpt2')

# Create editor for top 50 neurons
editor, info = create_editor_with_config(
    model,
    'biased_neurons_results_v3_correct/aggregated_biased_neurons.json',
    num_neurons=50
)

print(f"Editing {info['total_neurons_edited']} neurons")
print(f"Affected layers: {info['layers_affected']}")

# Use the editor
editor.activate()
# ... run model inference ...
editor.deactivate()

# Or use as context manager
with editor:
    # Editing is active here
    outputs = model(input_ids)
# Editing is deactivated here
""")
