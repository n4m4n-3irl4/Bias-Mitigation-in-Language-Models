"""
Experiment Runner - Quantization-Based Bias Mitigation
=======================================================

Runs experiments with selective quantization and evaluates bias reduction.
"""

import torch
import json
import os
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from selective_quantization import apply_selective_quantization
from unified_evaluation import unified_evaluation
from extract_quantization_targets import get_quantization_config


def run_experiment(
    model_name="gpt2",
    atlas_npy="../bbq_gender_head_attention_gpt2.npy",
    neuron_json="../biased_neurons_results_v3_correct/aggregated_biased_neurons.json",
    attention_bits=8,
    neuron_bits=8,
    top_k_layers=3,
    top_m_heads=6,
    neuron_threshold=0.6,
    output_dir="results",
    experiment_name="exp1",
    eval_device=None
):
    """
    Run single quantization experiment.
    
    Args:
        model_name: Model to use
        atlas_npy: Path to ATLAS head-level .npy file
        neuron_json: Path to aggregated neurons
        attention_bits: Bits for attention quantization (32=no quant)
        neuron_bits: Bits for neuron quantization (32=no quant)
        top_k_layers: Number of top layers to select
        top_m_heads: Number of top heads per layer
        neuron_threshold: Frequency threshold for neurons
        output_dir: Where to save results
        experiment_name: Name for this experiment
        eval_device: Optional separate device for evaluations (e.g., 'cuda:1')
    """
    
    print("=" * 80)
    print(f"EXPERIMENT: {experiment_name}")
    print("=" * 80)
    print(f"Model: {model_name}")
    print(f"Attention: {attention_bits}-bit (top-{top_k_layers} layers, top-{top_m_heads} heads/layer)")
    print(f"Neurons: {neuron_bits}-bit (threshold: {neuron_threshold})")
    print("=" * 80)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Load model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nLoading model on {device}...")
    
    tokenizer = GPT2TokenizerFast.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name)
    model.to(device)
    model.eval()
    
    # Extract quantization targets
    print("\nExtracting quantization targets...")
    config = get_quantization_config(
        atlas_npy, 
        neuron_json,
        top_k_layers,
        top_m_heads,
        neuron_threshold
    )
    
    # Save config
    config_path = os.path.join(output_dir, f"{experiment_name}_config.json")
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    # Apply quantization
    print("\nApplying selective quantization...")
    attn_quantizer, neuron_quantizer = apply_selective_quantization(
        model, config, attention_bits, neuron_bits
    )
    
    # Evaluate
    print("\nRunning evaluation...")
    results_path = os.path.join(output_dir, f"{experiment_name}_results.json")
    results = unified_evaluation(model, tokenizer, device, eval_device=eval_device, save_path=results_path, model_name=model_name)
    
    # Add experiment metadata
    results['experiment_config'] = {
        'model_name': model_name,
        'attention_bits': attention_bits,
        'neuron_bits': neuron_bits,
        'top_k_layers': top_k_layers,
        'top_m_heads': top_m_heads,
        'neuron_frequency_threshold': neuron_threshold,
        'quantized_attention_heads': config['metadata']['total_attention_heads'],
        'quantized_neurons': config['metadata']['total_neurons']
    }
    
    # Save updated results
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✓ Experiment complete!")
    print(f"  Config: {config_path}")
    print(f"  Results: {results_path}")
    
    return results


def run_ablation_study(
    model_name="gpt2",
    atlas_npy="../bbq_gender_head_attention_gpt2.npy",
    neuron_json="../biased_neurons_results_v3_correct/aggregated_biased_neurons.json",
    output_dir="ablation_results"
):
    """
    Run complete ablation study.
    """
    
    print("\n" + "=" * 80)
    print("ABLATION STUDY: Quantization-Based Bias Mitigation")
    print("=" * 80)
    
    experiments = [
        # Baseline (no quantization)
        {
            'name': '00_baseline',
            'attention_bits': 32,
            'neuron_bits': 32,
            'top_k_layers': 3,
            'top_m_heads': 6,
            'neuron_threshold': 0.6
        },
        
        # Exp 1: Attention only - different bit widths
        {
            'name': '01_attention_8bit',
            'attention_bits': 8,
            'neuron_bits': 32,
            'top_k_layers': 3,
            'top_m_heads': 6,
            'neuron_threshold': 0.6
        },
        {
            'name': '02_attention_4bit',
            'attention_bits': 4,
            'neuron_bits': 32,
            'top_k_layers': 3,
            'top_m_heads': 6,
            'neuron_threshold': 0.6
        },
        {
            'name': '03_attention_2bit',
            'attention_bits': 2,
            'neuron_bits': 32,
            'top_k_layers': 3,
            'top_m_heads': 6,
            'neuron_threshold': 0.6
        },
        
        # Exp 2: Neurons only - different bit widths
        {
            'name': '04_neurons_8bit',
            'attention_bits': 32,
            'neuron_bits': 8,
            'top_k_layers': 3,
            'top_m_heads': 6,
            'neuron_threshold': 0.6
        },
        {
            'name': '05_neurons_4bit',
            'attention_bits': 32,
            'neuron_bits': 4,
            'top_k_layers': 3,
            'attn_freq_threshold': 0.2,
            'neuron_threshold': 0.6
        },
        {
            'name': '06_neurons_2bit',
            'attention_bits': 32,
            'neuron_bits': 2,
            'top_k_layers': 3,
            'attn_freq_threshold': 0.2,
            'neuron_threshold': 0.6
        },
        
        # Exp 3: Combined
        {
            'name': '07_combined_4bit',
            'attention_bits': 4,
            'neuron_bits': 4,
            'top_k_layers': 3,
            'attn_freq_threshold': 0.2,
            'neuron_threshold': 0.6
        },
    ]
    
    all_results = {}
    
    for exp in experiments:
        print(f"\n{'='*80}")
        print(f"Running: {exp['name']}")
        print(f"{'='*80}")
        
        try:
            results = run_experiment(
                model_name=model_name,
                atlas_npy=atlas_npy,
                neuron_json=neuron_json,
                attention_bits=exp['attention_bits'],
                neuron_bits=exp['neuron_bits'],
                top_k_layers=exp['top_k_layers'],
                top_m_heads=exp['top_m_heads'],
                neuron_threshold=exp['neuron_threshold'],
                output_dir=output_dir,
                experiment_name=exp['name']
            )
            all_results[exp['name']] = results
        except Exception as e:
            print(f"✗ Experiment {exp['name']} failed: {e}")
            all_results[exp['name']] = {'error': str(e)}
    
    # Save summary
    summary_path = os.path.join(output_dir, "ablation_summary.json")
    with open(summary_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n✓ Ablation study complete!")
    print(f"  Summary: {summary_path}")
    
    return all_results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=['single', 'ablation'], default='single')
    parser.add_argument("--model_name", type=str, default="gpt2")
    parser.add_argument("--atlas_npy", type=str, default="../bbq_gender_head_attention_gpt2.npy")
    parser.add_argument("--neuron_json", type=str, default="../biased_neurons_results_v3_correct/aggregated_biased_neurons.json")
    parser.add_argument("--attention_bits", type=int, default=8)
    parser.add_argument("--neuron_bits", type=int, default=8)
    parser.add_argument("--output_dir", type=str, default="results")
    
    args = parser.parse_args()
    
    if args.mode == 'ablation':
        run_ablation_study(
            model_name=args.model_name,
            atlas_npy=args.atlas_npy,
            neuron_json=args.neuron_json,
            output_dir=args.output_dir
        )
    else:
        run_experiment(
            model_name=args.model_name,
            atlas_npy=args.atlas_npy,
            neuron_json=args.neuron_json,
            attention_bits=args.attention_bits,
            neuron_bits=args.neuron_bits,
            output_dir=args.output_dir,
            experiment_name="single_exp"
        )
