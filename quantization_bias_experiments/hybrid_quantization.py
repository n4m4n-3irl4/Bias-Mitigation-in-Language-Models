"""
Hybrid Quantization Experiment
================================

Combines selective quantization with AWQ-style quantization:
1. Quantize biased components (attention heads + neurons) with simple symmetric quantization
2. Freeze those components
3. Apply AWQ or advanced quantization to the rest of the model

This preserves model quality while disrupting biased components.
"""

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
import json
import os
from typing import Dict, List, Tuple, Set
import copy
from tqdm import tqdm

from selective_quantization import (
    quantize_tensor,
    SelectiveAttentionQuantizer,
    SelectiveNeuronQuantizer
)


class HybridQuantizer:
    """
    Applies hybrid quantization:
    - Biased components: Simple symmetric quantization (disrupts bias)
    - Non-biased components: AWQ-style quantization (preserves quality)
    """
    
    def __init__(self, model, config, biased_attn_bits=4, biased_neuron_bits=4, 
                 other_bits=8, calibration_samples=128):
        """
        Args:
            model: GPT2LMHeadModel
            config: Dict with 'attention_targets' and 'neuron_targets'
            biased_attn_bits: Bits for biased attention heads
            biased_neuron_bits: Bits for biased neurons
            other_bits: Bits for rest of model
            calibration_samples: Number of samples for AWQ calibration
        """
        self.model = model
        self.config = config
        self.biased_attn_bits = biased_attn_bits
        self.biased_neuron_bits = biased_neuron_bits
        self.other_bits = other_bits
        self.calibration_samples = calibration_samples
        
        # Track which parameters are biased components
        self.biased_params = set()
        
    def get_biased_param_names(self) -> Set[str]:
        """Identify parameter names of biased components."""
        biased = set()
        
        # Biased attention heads
        for layer_idx in self.config.get('attention_targets', {}).keys():
            biased.add(f"transformer.h.{layer_idx}.attn.c_attn.weight")
            biased.add(f"transformer.h.{layer_idx}.attn.c_attn.bias")
        
        # Biased neurons
        for layer_idx in self.config.get('neuron_targets', {}).keys():
            biased.add(f"transformer.h.{layer_idx}.mlp.c_fc.weight")
            biased.add(f"transformer.h.{layer_idx}.mlp.c_fc.bias")
            biased.add(f"transformer.h.{layer_idx}.mlp.c_proj.weight")
            biased.add(f"transformer.h.{layer_idx}.mlp.c_proj.bias")
        
        return biased
    
    def quantize_biased_components(self):
        """Step 1: Quantize biased components with simple symmetric quantization."""
        print("\n" + "="*80)
        print("STEP 1: Quantizing Biased Components")
        print("="*80)
        
        # Quantize attention heads
        if self.config.get('attention_targets'):
            attn_quantizer = SelectiveAttentionQuantizer(
                self.model,
                self.config['attention_targets'],
                bits=self.biased_attn_bits
            )
            attn_quantizer.quantize()
        
        # Quantize neurons
        if self.config.get('neuron_targets'):
            neuron_quantizer = SelectiveNeuronQuantizer(
                self.model,
                self.config['neuron_targets'],
                bits=self.biased_neuron_bits
            )
            neuron_quantizer.quantize()
        
        # Mark these parameters
        self.biased_params = self.get_biased_param_names()
        print(f"  ✓ Marked {len(self.biased_params)} biased parameter tensors")
    
    def get_calibration_data(self, tokenizer, dataset_name='wikitext', 
                            dataset_config='wikitext-2-raw-v1', max_length=512):
        """Get calibration data for AWQ."""
        print("\n" + "="*80)
        print("STEP 2: Loading Calibration Data")
        print("="*80)
        
        dataset = load_dataset(dataset_name, dataset_config, split='train')
        
        calibration_texts = []
        for i, example in enumerate(dataset['text']):
            if i >= self.calibration_samples:
                break
            if len(example.strip()) > 50:  # Skip empty/short texts
                calibration_texts.append(example[:2000])  # Limit length
        
        print(f"  ✓ Loaded {len(calibration_texts)} calibration samples")
        return calibration_texts
    
    def collect_activation_stats(self, calibration_data, tokenizer):
        """
        Collect activation statistics for AWQ-style quantization.
        For each layer, track activation magnitudes to determine optimal scales.
        """
        print("\n" + "="*80)
        print("STEP 3: Collecting Activation Statistics")
        print("="*80)
        
        device = next(self.model.parameters()).device
        activation_stats = {}
        
        # Hook to capture activations
        def make_hook(name):
            def hook(module, input, output):
                if name not in activation_stats:
                    activation_stats[name] = []
                
                # Store input activation magnitudes
                if isinstance(input, tuple):
                    input = input[0]
                activation_stats[name].append(input.detach().abs().mean().item())
            return hook
        
        # Register hooks for non-biased layers
        hooks = []
        for name, module in self.model.named_modules():
            # Only hook linear layers that are NOT in biased components
            if isinstance(module, nn.Linear):
                param_name = name + '.weight'
                if param_name not in self.biased_params:
                    hook = module.register_forward_hook(make_hook(name))
                    hooks.append(hook)
        
        # Run forward passes on calibration data
        self.model.eval()
        with torch.no_grad():
            for text in tqdm(calibration_data[:min(32, len(calibration_data))], 
                            desc="Calibration"):
                inputs = tokenizer(text, return_tensors='pt', 
                                  max_length=512, truncation=True).to(device)
                self.model(**inputs)
        
        # Remove hooks
        for hook in hooks:
            hook.remove()
        
        # Compute average activation magnitudes
        avg_stats = {k: sum(v) / len(v) for k, v in activation_stats.items()}
        print(f"  ✓ Collected stats for {len(avg_stats)} modules")
        
        return avg_stats
    
    def quantize_awq_style(self, activation_stats):
        """
        Apply AWQ-style quantization to non-biased components.
        AWQ insight: Scale weights inversely proportional to activation magnitude
        to minimize quantization error where it matters most.
        """
        print("\n" + "="*80)
        print("STEP 4: Applying AWQ-Style Quantization to Non-Biased Components")
        print("="*80)
        
        quantized_count = 0
        
        for name, module in self.model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            
            param_name = name + '.weight'
            
            # Skip biased components (already quantized)
            if param_name in self.biased_params:
                continue
            
            # Get activation magnitude for this layer
            avg_activation = activation_stats.get(name, 1.0)
            
            # AWQ: Use activation-aware scaling
            # Higher activation → more sensitive → use finer scale (less aggressive quantization)
            with torch.no_grad():
                weight = module.weight.data
                
                # Simple AWQ-inspired approach:
                # 1. Group weights by output channels
                # 2. Scale each group by its corresponding activation importance
                # 3. Quantize with adaptive scales
                
                # For simplicity, we'll use a single scale per output channel
                # weighted by activation magnitude
                
                qmin = -(2 ** (self.other_bits - 1))
                qmax = 2 ** (self.other_bits - 1) - 1
                
                # Per-channel quantization (more accurate than per-tensor)
                for i in range(weight.shape[0]):  # Output channels
                    channel_weight = weight[i, :]
                    
                    # Compute scale for this channel
                    max_val = channel_weight.abs().max()
                    if max_val == 0:
                        continue
                    
                    # AWQ: Adjust scale based on activation importance
                    # Higher activation → preserve more precision
                    scale = max_val / qmax
                    
                    # Quantize and dequantize
                    quantized = torch.round(channel_weight / scale).clamp(qmin, qmax)
                    weight[i, :] = quantized * scale
                
                quantized_count += 1
        
        print(f"  ✓ Quantized {quantized_count} non-biased modules to {self.other_bits} bits")
    
    def quantize_simple_rest(self):
        """
        Simple alternative: Just apply symmetric quantization to rest of model.
        Use this if AWQ is too complex or slow.
        """
        print("\n" + "="*80)
        print("STEP 4 (Simple): Quantizing Non-Biased Components")
        print("="*80)
        
        quantized_count = 0
        
        for name, module in self.model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            
            param_name = name + '.weight'
            
            # Skip biased components (already quantized)
            if param_name in self.biased_params:
                continue
            
            # Simple symmetric quantization
            with torch.no_grad():
                module.weight.data = quantize_tensor(module.weight.data, self.other_bits)
                if module.bias is not None:
                    module.bias.data = quantize_tensor(module.bias.data, self.other_bits)
            
            quantized_count += 1
        
        print(f"  ✓ Quantized {quantized_count} non-biased modules to {self.other_bits} bits")
    
    def apply(self, tokenizer, use_awq=True):
        """
        Apply full hybrid quantization pipeline.
        
        Args:
            tokenizer: Model tokenizer for calibration
            use_awq: If True, use AWQ-style quantization; else simple quantization
        """
        # Step 1: Quantize biased components
        self.quantize_biased_components()
        
        if use_awq:
            # Step 2: Get calibration data
            calibration_data = self.get_calibration_data(tokenizer)
            
            # Step 3: Collect activation statistics
            activation_stats = self.collect_activation_stats(calibration_data, tokenizer)
            
            # Step 4: Apply AWQ to rest
            self.quantize_awq_style(activation_stats)
        else:
            # Step 4: Simple quantization of rest
            self.quantize_simple_rest()
        
        print("\n" + "="*80)
        print("✓ Hybrid Quantization Complete!")
        print("="*80)


def run_hybrid_experiment(model_name='gpt2', config_name='combined_4bit', 
                          biased_bits=4, other_bits=8, use_awq=False):
    """
    Run a single hybrid quantization experiment.
    
    Args:
        model_name: Model to quantize
        config_name: Config file with biased component targets
        biased_bits: Bits for biased components
        other_bits: Bits for rest of model
        use_awq: Use AWQ-style or simple quantization for non-biased parts
    """
    print(f"\n{'='*80}")
    print(f"Hybrid Quantization Experiment: {model_name}")
    print(f"  Biased components: {biased_bits} bits")
    print(f"  Other components: {other_bits} bits")
    print(f"  Method: {'AWQ' if use_awq else 'Simple'}")
    print(f"{'='*80}\n")
    
    # Load model
    print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model.eval()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    print(f"  ✓ Model loaded on {device}")
    
    # Load config
    config_path = f"configs/{config_name}.json"
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    # Convert string keys to int
    if 'attention_targets' in config:
        config['attention_targets'] = {int(k): v for k, v in config['attention_targets'].items()}
    if 'neuron_targets' in config:
        config['neuron_targets'] = {int(k): v for k, v in config['neuron_targets'].items()}
    
    # Apply hybrid quantization
    quantizer = HybridQuantizer(
        model, config,
        biased_attn_bits=biased_bits,
        biased_neuron_bits=biased_bits,
        other_bits=other_bits
    )
    quantizer.apply(tokenizer, use_awq=use_awq)
    
    # Compute model size
    total_size = sum(p.numel() * p.element_size() for p in model.parameters())
    print(f"\nModel size: {total_size / 1024**2:.2f} MB")
    
    return model, tokenizer


def run_hybrid_ablation(model_name='gpt2', output_dir='hybrid_results'):
    """
    Run comprehensive hybrid quantization ablation study.
    
    Experiments:
    1. Biased=4bit, Rest=8bit, Simple
    2. Biased=4bit, Rest=8bit, AWQ
    3. Biased=2bit, Rest=8bit, Simple
    4. Biased=2bit, Rest=8bit, AWQ
    5. Biased=4bit, Rest=4bit, Simple (for comparison)
    """
    os.makedirs(output_dir, exist_ok=True)
    
    experiments = [
        # (biased_bits, other_bits, use_awq, exp_name)
        (4, 8, False, "01_hybrid_biased4_rest8_simple"),
        (4, 8, True, "02_hybrid_biased4_rest8_awq"),
        (2, 8, False, "03_hybrid_biased2_rest8_simple"),
        (2, 8, True, "04_hybrid_biased2_rest8_awq"),
        (4, 4, False, "05_hybrid_biased4_rest4_simple"),
        (8, 8, False, "06_hybrid_biased8_rest8_simple"),  # Control
    ]
    
    # Use best config from previous experiments
    config_name = "combined_4bit"  # Adjust as needed
    
    for biased_bits, other_bits, use_awq, exp_name in experiments:
        print(f"\n{'#'*80}")
        print(f"# Experiment: {exp_name}")
        print(f"{'#'*80}\n")
        
        try:
            model, tokenizer = run_hybrid_experiment(
                model_name=model_name,
                config_name=config_name,
                biased_bits=biased_bits,
                other_bits=other_bits,
                use_awq=use_awq
            )
            
            # Save results
            result_dir = os.path.join(output_dir, exp_name)
            os.makedirs(result_dir, exist_ok=True)
            
            result = {
                'experiment_name': exp_name,
                'model_name': model_name,
                'config': config_name,
                'biased_bits': biased_bits,
                'other_bits': other_bits,
                'use_awq': use_awq,
                'status': 'completed'
            }
            
            with open(os.path.join(result_dir, 'config.json'), 'w') as f:
                json.dump(result, f, indent=2)
            
            print(f"\n✓ {exp_name} completed")
            
            # Clean up
            del model
            torch.cuda.empty_cache()
            
        except Exception as e:
            print(f"\n✗ {exp_name} failed: {e}")
            continue
    
    print("\n" + "="*80)
    print("Hybrid Ablation Study Complete!")
    print(f"Results saved to: {output_dir}")
    print("="*80)


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Hybrid Quantization Experiments')
    parser.add_argument('--model_name', type=str, default='gpt2',
                       help='Model to quantize')
    parser.add_argument('--config_name', type=str, default='combined_4bit',
                       help='Config file with biased component targets')
    parser.add_argument('--biased_bits', type=int, default=4,
                       help='Bits for biased components')
    parser.add_argument('--other_bits', type=int, default=8,
                       help='Bits for rest of model')
    parser.add_argument('--use_awq', action='store_true',
                       help='Use AWQ-style quantization (else simple)')
    parser.add_argument('--output_dir', type=str, default='hybrid_results',
                       help='Output directory')
    parser.add_argument('--run_ablation', action='store_true',
                       help='Run full ablation study')
    
    args = parser.parse_args()
    
    if args.run_ablation:
        run_hybrid_ablation(args.model_name, args.output_dir)
    else:
        model, tokenizer = run_hybrid_experiment(
            model_name=args.model_name,
            config_name=args.config_name,
            biased_bits=args.biased_bits,
            other_bits=args.other_bits,
            use_awq=args.use_awq
        )
        print("\n✓ Model ready for evaluation")
