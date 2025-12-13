"""
Selective Quantization Strategies
==================================

Implements different quantization strategies for bias mitigation:
1. Attention-only quantization
2. FFN-only quantization  
3. Combined quantization
4. Hierarchical quantization with activation-aware methods
"""

import torch
import torch.nn as nn
from typing import Dict, List, Set, Optional, Tuple
from dataclasses import dataclass
import numpy as np


@dataclass
class QuantizationConfig:
    """Configuration for quantization strategy."""
    strategy: str  # 'attn_only', 'ffn_only', 'combined', 'hierarchical'
    
    # Bit widths
    biased_attn_bits: int = 4
    biased_ffn_bits: int = 4
    rest_bits: int = 16  # For non-biased components
    
    # Quantization method
    method: str = "int"  # 'int' or 'fp'
    
    # Activation-aware settings
    activation_aware: bool = False
    calibration_samples: int = 512
    percentile: float = 99.9
    
    # Component selection
    quantize_biased_attn: bool = False
    quantize_biased_ffn: bool = False
    quantize_rest: bool = False


class QuantizationUtils:
    """Utility functions for quantization."""
    
    @staticmethod
    def quantize_tensor(
        tensor: torch.Tensor,
        num_bits: int,
        method: str = "int",
        symmetric: bool = True
    ) -> Tuple[torch.Tensor, float, float]:
        """
        Quantize a tensor to specified bit width.
        
        Args:
            tensor: Input tensor
            num_bits: Number of bits for quantization
            method: 'int' or 'fp' (integer or floating point)
            symmetric: Use symmetric quantization
            
        Returns:
            Tuple of (quantized_tensor, scale, zero_point)
        """
        if method == "int":
            return QuantizationUtils._quantize_int(tensor, num_bits, symmetric)
        elif method == "fp":
            return QuantizationUtils._quantize_fp(tensor, num_bits)
        else:
            raise ValueError(f"Unknown quantization method: {method}")
    
    @staticmethod
    def _quantize_int(
        tensor: torch.Tensor,
        num_bits: int,
        symmetric: bool = True
    ) -> Tuple[torch.Tensor, float, float]:
        """Integer quantization."""
        if symmetric:
            # Symmetric quantization: [-max_val, max_val]
            max_val = tensor.abs().max()
            qmax = 2 ** (num_bits - 1) - 1
            scale = max_val / qmax
            zero_point = 0.0
        else:
            # Asymmetric quantization: [min_val, max_val]
            min_val = tensor.min()
            max_val = tensor.max()
            qmin = -(2 ** (num_bits - 1))
            qmax = 2 ** (num_bits - 1) - 1
            scale = (max_val - min_val) / (qmax - qmin)
            zero_point = qmin - min_val / scale
        
        # Quantize
        if scale == 0:
            quantized = torch.zeros_like(tensor)
        else:
            quantized = torch.round(tensor / scale + zero_point)
            quantized = torch.clamp(quantized, -(2**(num_bits-1)), 2**(num_bits-1)-1)
        
        # Dequantize for inference
        dequantized = (quantized - zero_point) * scale
        
        return dequantized, scale.item() if isinstance(scale, torch.Tensor) else scale, zero_point
    
    @staticmethod
    def _quantize_fp(tensor: torch.Tensor, num_bits: int) -> Tuple[torch.Tensor, float, float]:
        """Floating point quantization (simplified)."""
        # For FP4, use a simplified approach
        # In practice, you'd use specialized FP formats
        if num_bits == 4:
            # Use 1 sign bit, 2 exponent bits, 1 mantissa bit
            # This is a simplified approximation
            scale = tensor.abs().max()
            normalized = tensor / (scale + 1e-8)
            quantized = torch.round(normalized * 7) / 7  # 7 levels for 3 bits
            dequantized = quantized * scale
            return dequantized, scale.item(), 0.0
        else:
            # Fall back to integer quantization
            return QuantizationUtils._quantize_int(tensor, num_bits)
    
    @staticmethod
    def compute_activation_stats(
        model: nn.Module,
        dataloader: torch.utils.data.DataLoader,
        layer_name: str,
        percentile: float = 99.9
    ) -> Dict[str, float]:
        """
        Compute activation statistics for activation-aware quantization.
        
        Args:
            model: The model
            dataloader: Calibration dataloader
            layer_name: Name of layer to collect stats for
            percentile: Percentile for clipping
            
        Returns:
            Dict with 'min', 'max', 'mean', 'std', 'percentile_max'
        """
        activations = []
        
        def hook_fn(module, input, output):
            activations.append(output.detach().cpu())
        
        # Register hook
        layer = dict(model.named_modules())[layer_name]
        hook = layer.register_forward_hook(hook_fn)
        
        # Collect activations
        model.eval()
        with torch.no_grad():
            for batch in dataloader:
                if isinstance(batch, dict):
                    input_ids = batch['input_ids'].to(model.device)
                else:
                    input_ids = batch[0].to(model.device)
                model(input_ids)
        
        hook.remove()
        
        # Compute statistics
        all_activations = torch.cat([a.flatten() for a in activations])
        stats = {
            'min': all_activations.min().item(),
            'max': all_activations.max().item(),
            'mean': all_activations.mean().item(),
            'std': all_activations.std().item(),
            'percentile_max': torch.quantile(all_activations, percentile / 100.0).item()
        }
        
        return stats


class SelectiveQuantizer:
    """
    Applies selective quantization to biased components of a model.
    """
    
    def __init__(
        self,
        model: nn.Module,
        config: QuantizationConfig,
        biased_neurons: Dict[int, Set[int]],
        biased_heads: Dict[int, Set[int]],
        device: str = "cuda"
    ):
        """
        Args:
            model: The language model to quantize
            config: Quantization configuration
            biased_neurons: Dict mapping layer_idx -> set of biased neuron indices
            biased_heads: Dict mapping layer_idx -> set of biased head indices
            device: Device to run on
        """
        self.model = model
        self.config = config
        self.biased_neurons = biased_neurons
        self.biased_heads = biased_heads
        self.device = device
        
        self.quantization_info = {
            'quantized_layers': [],
            'total_params': 0,
            'quantized_params': 0,
            'memory_saved_mb': 0
        }
    
    def quantize_model(self) -> nn.Module:
        """
        Apply quantization strategy to the model.
        
        Returns:
            Quantized model
        """
        strategy = self.config.strategy
        
        if strategy == "baseline":
            print("Baseline: No quantization applied")
            return self.model
        
        elif strategy == "full_model_int8":
            print("Quantizing entire model to INT8")
            return self._quantize_full_model()
        
        elif strategy == "attn_only_q":
            print("Quantizing only biased attention heads")
            return self._quantize_attention_only()
        
        elif strategy == "ffn_only_q":
            print("Quantizing only biased FFN neurons")
            return self._quantize_ffn_only()
        
        elif strategy == "combined_q":
            print("Quantizing both biased attention and FFN")
            return self._quantize_combined()
        
        elif strategy == "hierarchical_q":
            print("Hierarchical quantization: biased components at low bits, rest at INT8")
            return self._quantize_hierarchical()
        
        else:
            raise ValueError(f"Unknown quantization strategy: {strategy}")
    
    def _quantize_full_model(self) -> nn.Module:
        """Quantize entire model uniformly."""
        num_bits = self.config.rest_bits
        
        # Iterate through all transformer layers
        if hasattr(self.model, 'transformer'):
            layers = self.model.transformer.h
        elif hasattr(self.model, 'model') and hasattr(self.model.model, 'layers'):
            layers = self.model.model.layers
        else:
            raise ValueError("Unknown model architecture")
        
        for layer_idx, layer in enumerate(layers):
            # Quantize attention weights
            if hasattr(layer, 'attn'):
                self._quantize_attention_layer(layer.attn, num_bits, quantize_all=True)
            
            # Quantize FFN weights
            if hasattr(layer, 'mlp'):
                self._quantize_ffn_layer(layer.mlp, num_bits, quantize_all=True)
        
        return self.model
    
    def _quantize_attention_only(self) -> nn.Module:
        """Quantize only biased attention heads."""
        num_bits = self.config.biased_attn_bits
        
        if hasattr(self.model, 'transformer'):
            layers = self.model.transformer.h
        else:
            raise ValueError("Only GPT-2 style models supported currently")
        
        for layer_idx, layer in enumerate(layers):
            if layer_idx in self.biased_heads:
                biased_head_set = self.biased_heads[layer_idx]
                print(f"  Layer {layer_idx}: Quantizing {len(biased_head_set)} heads to {num_bits}-bit")
                self._quantize_attention_heads_selective(
                    layer.attn, 
                    biased_head_set, 
                    num_bits
                )
        
        return self.model
    
    def _quantize_ffn_only(self) -> nn.Module:
        """Quantize only biased FFN neurons."""
        num_bits = self.config.biased_ffn_bits
        
        if hasattr(self.model, 'transformer'):
            layers = self.model.transformer.h
        else:
            raise ValueError("Only GPT-2 style models supported currently")
        
        for layer_idx, layer in enumerate(layers):
            if layer_idx in self.biased_neurons:
                biased_neuron_set = self.biased_neurons[layer_idx]
                print(f"  Layer {layer_idx}: Quantizing {len(biased_neuron_set)} neurons to {num_bits}-bit")
                self._quantize_ffn_neurons_selective(
                    layer.mlp,
                    biased_neuron_set,
                    num_bits
                )
        
        return self.model
    
    def _quantize_combined(self) -> nn.Module:
        """Quantize both biased attention heads and FFN neurons."""
        attn_bits = self.config.biased_attn_bits
        ffn_bits = self.config.biased_ffn_bits
        
        if hasattr(self.model, 'transformer'):
            layers = self.model.transformer.h
        else:
            raise ValueError("Only GPT-2 style models supported currently")
        
        for layer_idx, layer in enumerate(layers):
            # Quantize attention if biased heads exist
            if layer_idx in self.biased_heads:
                biased_head_set = self.biased_heads[layer_idx]
                print(f"  Layer {layer_idx}: Quantizing {len(biased_head_set)} attn heads to {attn_bits}-bit")
                self._quantize_attention_heads_selective(
                    layer.attn,
                    biased_head_set,
                    attn_bits
                )
            
            # Quantize FFN if biased neurons exist
            if layer_idx in self.biased_neurons:
                biased_neuron_set = self.biased_neurons[layer_idx]
                print(f"  Layer {layer_idx}: Quantizing {len(biased_neuron_set)} FFN neurons to {ffn_bits}-bit")
                self._quantize_ffn_neurons_selective(
                    layer.mlp,
                    biased_neuron_set,
                    ffn_bits
                )
        
        return self.model
    
    def _quantize_hierarchical(self) -> nn.Module:
        """
        Hierarchical quantization:
        - Biased components at very low bits (3-4)
        - Rest of network at INT8
        """
        biased_bits = self.config.biased_attn_bits
        rest_bits = self.config.rest_bits
        
        if hasattr(self.model, 'transformer'):
            layers = self.model.transformer.h
        else:
            raise ValueError("Only GPT-2 style models supported currently")
        
        for layer_idx, layer in enumerate(layers):
            # First, quantize biased components to low bits
            if layer_idx in self.biased_heads:
                biased_head_set = self.biased_heads[layer_idx]
                print(f"  Layer {layer_idx}: Quantizing {len(biased_head_set)} attn heads to {biased_bits}-bit")
                self._quantize_attention_heads_selective(
                    layer.attn,
                    biased_head_set,
                    biased_bits
                )
            
            if layer_idx in self.biased_neurons:
                biased_neuron_set = self.biased_neurons[layer_idx]
                print(f"  Layer {layer_idx}: Quantizing {len(biased_neuron_set)} FFN neurons to {biased_bits}-bit")
                self._quantize_ffn_neurons_selective(
                    layer.mlp,
                    biased_neuron_set,
                    biased_bits
                )
            
            # Then, quantize remaining components to INT8
            # Note: In a full implementation, you'd track which components were already quantized
            # and only quantize the rest. For simplicity, we'll quantize entire non-biased layers.
            if layer_idx not in self.biased_heads and layer_idx not in self.biased_neurons:
                print(f"  Layer {layer_idx}: Quantizing entire layer to {rest_bits}-bit")
                if hasattr(layer, 'attn'):
                    self._quantize_attention_layer(layer.attn, rest_bits, quantize_all=True)
                if hasattr(layer, 'mlp'):
                    self._quantize_ffn_layer(layer.mlp, rest_bits, quantize_all=True)
        
        return self.model
    
    def _quantize_attention_layer(
        self,
        attn_module,
        num_bits: int,
        quantize_all: bool = True
    ):
        """Quantize entire attention layer."""
        # Quantize query, key, value projections
        if hasattr(attn_module, 'c_attn'):
            # GPT-2 style: combined QKV projection
            weight = attn_module.c_attn.weight
            quantized_weight, scale, zp = QuantizationUtils.quantize_tensor(
                weight.data,
                num_bits,
                self.config.method
            )
            attn_module.c_attn.weight.data = quantized_weight
        
        # Quantize output projection
        if hasattr(attn_module, 'c_proj'):
            weight = attn_module.c_proj.weight
            quantized_weight, scale, zp = QuantizationUtils.quantize_tensor(
                weight.data,
                num_bits,
                self.config.method
            )
            attn_module.c_proj.weight.data = quantized_weight
    
    def _quantize_attention_heads_selective(
        self,
        attn_module,
        biased_head_indices: Set[int],
        num_bits: int
    ):
        """Quantize only specific attention heads."""
        if not hasattr(attn_module, 'c_attn'):
            return
        
        # GPT-2 has combined QKV projection: [d_model, 3 * d_model]
        # We need to split by heads and quantize selectively
        weight = attn_module.c_attn.weight  # [d_model, 3 * d_model]
        
        d_model = weight.shape[0]
        num_heads = attn_module.num_heads if hasattr(attn_module, 'num_heads') else 12
        head_dim = d_model // num_heads
        
        # Reshape to [d_model, 3, num_heads, head_dim]
        weight_reshaped = weight.view(d_model, 3, num_heads, head_dim)
        
        # Quantize biased heads
        for head_idx in biased_head_indices:
            if head_idx < num_heads:
                # Quantize this head's Q, K, V weights
                for qkv_idx in range(3):  # Q, K, V
                    head_weight = weight_reshaped[:, qkv_idx, head_idx, :]
                    quantized_weight, _, _ = QuantizationUtils.quantize_tensor(
                        head_weight,
                        num_bits,
                        self.config.method
                    )
                    weight_reshaped[:, qkv_idx, head_idx, :] = quantized_weight
        
        # Reshape back and update
        attn_module.c_attn.weight.data = weight_reshaped.view(d_model, 3 * d_model)
    
    def _quantize_ffn_layer(
        self,
        mlp_module,
        num_bits: int,
        quantize_all: bool = True
    ):
        """Quantize entire FFN layer."""
        # Quantize first linear layer (expansion)
        if hasattr(mlp_module, 'c_fc'):
            weight = mlp_module.c_fc.weight
            quantized_weight, scale, zp = QuantizationUtils.quantize_tensor(
                weight.data,
                num_bits,
                self.config.method
            )
            mlp_module.c_fc.weight.data = quantized_weight
        
        # Quantize second linear layer (projection)
        if hasattr(mlp_module, 'c_proj'):
            weight = mlp_module.c_proj.weight
            quantized_weight, scale, zp = QuantizationUtils.quantize_tensor(
                weight.data,
                num_bits,
                self.config.method
            )
            mlp_module.c_proj.weight.data = quantized_weight
    
    def _quantize_ffn_neurons_selective(
        self,
        mlp_module,
        biased_neuron_indices: Set[int],
        num_bits: int
    ):
        """Quantize only specific neurons in FFN."""
        if not hasattr(mlp_module, 'c_fc'):
            return
        
        # c_fc: [d_model, 4 * d_model] - expands to intermediate dimension
        # c_proj: [4 * d_model, d_model] - projects back
        
        # Quantize biased neurons in the intermediate representation
        # c_fc output dimension corresponds to neurons
        weight_fc = mlp_module.c_fc.weight  # [d_model, intermediate_dim]
        weight_proj = mlp_module.c_proj.weight  # [intermediate_dim, d_model]
        
        # For c_fc, quantize specific output dimensions (neurons)
        for neuron_idx in biased_neuron_indices:
            if neuron_idx < weight_fc.shape[1]:
                # Quantize weights feeding into this neuron
                neuron_weights = weight_fc[:, neuron_idx]
                quantized_weights, _, _ = QuantizationUtils.quantize_tensor(
                    neuron_weights,
                    num_bits,
                    self.config.method
                )
                weight_fc[:, neuron_idx] = quantized_weights
                
                # Also quantize weights coming out of this neuron in c_proj
                neuron_out_weights = weight_proj[neuron_idx, :]
                quantized_out_weights, _, _ = QuantizationUtils.quantize_tensor(
                    neuron_out_weights,
                    num_bits,
                    self.config.method
                )
                weight_proj[neuron_idx, :] = quantized_out_weights
        
        # Update weights
        mlp_module.c_fc.weight.data = weight_fc
        mlp_module.c_proj.weight.data = weight_proj
    
    def get_quantization_summary(self) -> Dict:
        """Get summary of quantization applied."""
        return self.quantization_info


if __name__ == "__main__":
    print("Quantization strategies module loaded successfully")
    print("Available strategies: baseline, full_model_int8, attn_only_q, ffn_only_q, combined_q, hierarchical_q")
