"""
Selective Quantization Module
==============================

Implements selective quantization of:
1. Attention heads (Q, K, V projections)
2. FFN neurons (specific indices in c_fc and c_proj)
"""

import torch
import torch.nn as nn
from typing import Dict, List, Tuple
import copy


def quantize_tensor(tensor, bits=8):
    """
    Quantize a tensor to N bits using symmetric quantization.
    
    Args:
        tensor: Float tensor to quantize
        bits: Number of bits (2, 4, or 8)
    
    Returns:
        Quantized tensor (still in float, but with limited precision)
    """
    if bits == 32 or tensor.numel() == 0:
        return tensor  # No quantization or empty tensor
    
    # Symmetric quantization
    qmin = -(2 ** (bits - 1))
    qmax = 2 ** (bits - 1) - 1
    
    # Compute scale
    max_val = tensor.abs().max()
    scale = max_val / qmax
    
    if scale == 0:
        return tensor
    
    # Quantize
    quantized = torch.round(tensor / scale).clamp(qmin, qmax)
    
    # Dequantize back to float
    dequantized = quantized * scale
    
    return dequantized


class SelectiveAttentionQuantizer:
    """Quantizes specific attention heads."""
    
    def __init__(self, model, attention_targets: Dict[int, List[int]], bits=8):
        """
        Args:
            model: GPT2LMHeadModel
            attention_targets: {layer_idx: [head_indices]}
            bits: Quantization bits
        """
        self.model = model
        self.attention_targets = attention_targets
        self.bits = bits
        self.original_weights = {}
        
    def quantize(self):
        """Apply quantization to target attention heads."""
        print(f"\nQuantizing attention heads to {self.bits} bits...")
        
        for layer_idx, head_indices in self.attention_targets.items():
            if layer_idx >= len(self.model.transformer.h):
                continue
                
            attn_module = self.model.transformer.h[layer_idx].attn
            
            # Get dimensions
            n_heads = attn_module.num_heads
            head_dim = attn_module.head_dim
            
            # Quantize Q, K, V for specific heads
            for weight_name in ['c_attn']:  # c_attn contains Q, K, V
                weight = getattr(attn_module, weight_name).weight
                
                # Save original
                key = f"layer_{layer_idx}_{weight_name}"
                self.original_weights[key] = weight.data.clone()
                
                # Quantize specific heads
                # c_attn has shape [3*embed_dim, embed_dim] (Q, K, V stacked)
                embed_dim = weight.shape[1]
                
                with torch.no_grad():
                    for head_idx in head_indices:
                        if head_idx >= n_heads:
                            continue
                        
                        # Each head's weights span head_dim columns
                        # For Q, K, V (3 sets)
                        for qkv_idx in range(3):  # Q, K, V
                            start_row = qkv_idx * embed_dim + head_idx * head_dim
                            end_row = start_row + head_dim
                            
                            # Quantize this head's weights
                            weight.data[start_row:end_row, :] = quantize_tensor(
                                weight.data[start_row:end_row, :], 
                                self.bits
                            )
        
        print(f"  ✓ Quantized {sum(len(h) for h in self.attention_targets.values())} heads")
    
    def restore(self):
        """Restore original weights."""
        for key, original_weight in self.original_weights.items():
            parts = key.split('_')
            layer_idx = int(parts[1])
            weight_name = '_'.join(parts[2:])
            
            attn_module = self.model.transformer.h[layer_idx].attn
            getattr(attn_module, weight_name).weight.data.copy_(original_weight)


class SelectiveNeuronQuantizer:
    """Quantizes specific FFN neurons."""
    
    def __init__(self, model, neuron_targets: Dict[int, List[Tuple[int, int, float]]], bits=8):
        """
        Args:
            model: GPT2LMHeadModel
            neuron_targets: {layer_idx: [(neuron_idx, frequency, score)]}
            bits: Quantization bits
        """
        self.model = model
        self.neuron_targets = neuron_targets
        self.bits = bits
        self.original_weights = {}
        
    def quantize(self):
        """Apply quantization to target neurons."""
        print(f"\nQuantizing FFN neurons to {self.bits} bits...")
        
        for layer_idx, neurons in self.neuron_targets.items():
            if layer_idx >= len(self.model.transformer.h):
                continue
                
            mlp_module = self.model.transformer.h[layer_idx].mlp
            
            # Quantize c_fc (input to FFN)
            c_fc_weight = mlp_module.c_fc.weight
            key_fc = f"layer_{layer_idx}_c_fc"
            self.original_weights[key_fc] = c_fc_weight.data.clone()
            
            # Quantize c_proj (output from FFN)
            c_proj_weight = mlp_module.c_proj.weight
            key_proj = f"layer_{layer_idx}_c_proj"
            self.original_weights[key_proj] = c_proj_weight.data.clone()
            
            with torch.no_grad():
                for neuron_idx, _, _ in neurons:
                    # c_fc: [ffn_size, embed_dim] - quantize row for this neuron
                    if neuron_idx < c_fc_weight.shape[0]:
                        c_fc_weight.data[neuron_idx, :] = quantize_tensor(
                            c_fc_weight.data[neuron_idx, :],
                            self.bits
                        )
                    
                    # c_proj: [embed_dim, ffn_size] - quantize column for this neuron
                    if neuron_idx < c_proj_weight.shape[1]:
                        c_proj_weight.data[:, neuron_idx] = quantize_tensor(
                            c_proj_weight.data[:, neuron_idx],
                            self.bits
                        )
        
        total_neurons = sum(len(n) for n in self.neuron_targets.values())
        print(f"  ✓ Quantized {total_neurons} neurons")
    
    def restore(self):
        """Restore original weights."""
        for key, original_weight in self.original_weights.items():
            parts = key.split('_')
            layer_idx = int(parts[1])
            weight_name = '_'.join(parts[2:])
            
            mlp_module = self.model.transformer.h[layer_idx].mlp
            getattr(mlp_module, weight_name).weight.data.copy_(original_weight)


def apply_selective_quantization(model, config, attention_bits=8, neuron_bits=8):
    """
    Apply selective quantization based on config.
    
    Args:
        model: GPT2LMHeadModel
        config: Dict with 'attention_targets' and 'neuron_targets'
        attention_bits: Bits for attention quantization
        neuron_bits: Bits for neuron quantization
    
    Returns:
        Tuple of quantizers (can be used to restore)
    """
    attn_quantizer = SelectiveAttentionQuantizer(
        model, 
        config['attention_targets'],
        attention_bits
    )
    attn_quantizer.quantize()
    
    neuron_quantizer = SelectiveNeuronQuantizer(
        model,
        config['neuron_targets'],
        neuron_bits
    )
    neuron_quantizer.quantize()
    
    return attn_quantizer, neuron_quantizer


if __name__ == "__main__":
    # Test quantization
    from transformers import GPT2LMHeadModel
    import json
    
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    
    # Dummy config
    config = {
        'attention_targets': {10: [0, 1, 2], 11: [5, 6]},
        'neuron_targets': {10: [(100, 25, 0.5), (200, 24, 0.4)]}
    }
    
    print("Testing selective quantization...")
    attn_q, neuron_q = apply_selective_quantization(model, config, 4, 4)
    print("✓ Quantization applied successfully")
    
    # Restore
    attn_q.restore()
    neuron_q.restore()
    print("✓ Weights restored")
