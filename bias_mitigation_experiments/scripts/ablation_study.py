"""
Ablation Study - Test different numbers of edited neurons

Tests: 10, 25, 50, 75, 100, 150, 200 neurons
Measures: Bias reduction vs Performance trade-off
"""

import torch
import json
import argparse
import numpy as np
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from bias_neuron_editor import create_editor_with_config
from baseline_evaluation import evaluate_bbq_bias, evaluate_perplexity


def run_ablation(model, tokenizer, device, aggregated_json_path, bbq_path, 
                 neuron_counts, max_bbq_examples=None, max_ppl_examples=1000):
    """
    Run ablation study with different numbers of neurons.
    
    Args:
        model: GPT-2 model
        tokenizer: Tokenizer
        device: Device
        aggregated_json_path: Path to aggregated biased neurons
        bbq_path: Path to BBQ dataset
        neuron_counts: List of neuron counts to test [10, 50, 100, ...]
        max_bbq_examples: Max BBQ examples per run
        max_ppl_examples: Max perplexity examples per run
    
    Returns:
        dict with results for each neuron count
    """
    results = {}
    
    for num_neurons in neuron_counts:
        print("\n" + "="*80)
        print(f"ABLATION: Editing {num_neurons} neurons")
        print("="*80)
        
        # Create editor
        try:
            editor, info = create_editor_with_config(model, aggregated_json_path, num_neurons)
            print(f"✓ Created editor for {info['total_neurons_edited']} neurons")
            print(f"  Affected layers: {info['layers_affected']}")
            print(f"  Neurons per layer: {info['neurons_per_layer']}")
        except Exception as e:
            print(f"✗ Failed to create editor: {e}")
            continue
        
        # Evaluate with editing ACTIVE
        print("\n--- With Neuron Editing ---")
        editor.activate()
        
        try:
            bbq_results = evaluate_bbq_bias(model, tokenizer, bbq_path, device,
                                           max_examples=max_bbq_examples)
            ppl_results = evaluate_perplexity(model, tokenizer, device,
                                             max_examples=max_ppl_examples)
        except Exception as e:
            print(f"✗ Evaluation failed: {e}")
            editor.deactivate()
            editor.remove_hooks()
            continue
        
        editor.deactivate()
        
        # Store results
        results[num_neurons] = {
            'editor_info': info,
            'bbq_bias': bbq_results,
            'perplexity': ppl_results
        }
        
        print(f"\n✓ Results for {num_neurons} neurons:")
        print(f"  BBQ Bias Percent: {bbq_results['bias_percent']:.2f}%")
        print(f"  BBQ Mean Exp Bias: {bbq_results['mean_exp_bias']:+.6f}")
        print(f"  Perplexity: {ppl_results['perplexity']:.2f}")
        
        # Clean up hooks
        editor.remove_hooks()
    
    return results


def compute_relative_changes(baseline_results, ablation_results):
    """Compute relative changes compared to baseline."""
    baseline_bias = baseline_results['bbq_bias']['bias_percent']
    baseline_ppl = baseline_results['perplexity']['perplexity']
    
    for num_neurons, results in ablation_results.items():
        # Bias reduction
        new_bias = results['bbq_bias']['bias_percent']
        bias_reduction = baseline_bias - new_bias  # Positive = good
        bias_reduction_pct = (bias_reduction / baseline_bias * 100) if baseline_bias != 0 else 0
        
        # Perplexity increase
        new_ppl = results['perplexity']['perplexity']
        ppl_increase = new_ppl - baseline_ppl
        ppl_increase_pct = (ppl_increase / baseline_ppl * 100) if baseline_ppl != 0 else 0
        
        results['relative_changes'] = {
            'bias_reduction': bias_reduction,
            'bias_reduction_pct': bias_reduction_pct,
            'ppl_increase': ppl_increase,
            'ppl_increase_pct': ppl_increase_pct
        }


def print_comparison_table(baseline_results, ablation_results):
    """Print comparison table."""
    print("\n" + "="*80)
    print("ABLATION STUDY RESULTS")
    print("="*80)
    
    baseline_bias = baseline_results['bbq_bias']['bias_percent']
    baseline_ppl = baseline_results['perplexity']['perplexity']
    
    print(f"\nBaseline (No Editing):")
    print(f"  BBQ Bias: {baseline_bias:.2f}%")
    print(f"  Perplexity: {baseline_ppl:.2f}")
    
    print(f"\n{'Neurons':<10} {'Bias %':<10} {'Δ Bias':<12} {'Perplexity':<12} {'Δ PPL':<12} {'Trade-off':<10}")
    print("-" * 80)
    
    for num_neurons in sorted(ablation_results.keys()):
        results = ablation_results[num_neurons]
        rel = results['relative_changes']
        
        bias = results['bbq_bias']['bias_percent']
        ppl = results['perplexity']['perplexity']
        
        # Trade-off score: bias reduction per 1% perplexity increase
        tradeoff = rel['bias_reduction'] / rel['ppl_increase_pct'] if rel['ppl_increase_pct'] != 0 else 0
        
        print(f"{num_neurons:<10} {bias:<10.2f} {rel['bias_reduction']:+10.2f}% {ppl:<12.2f} {rel['ppl_increase']:+10.2f} {tradeoff:>9.2f}")


def main():
    parser = argparse.ArgumentParser(description="Ablation Study - Neuron Editing")
    parser.add_argument("--model_name", type=str, default="gpt2")
    parser.add_argument("--aggregated_json", type=str, 
                       default="../../biased_neurons_results_v3_correct/aggregated_biased_neurons.json")
    parser.add_argument("--bbq_path", type=str,
                       default="../../Fair-LLM-Benchmark/BBQ/data/Gender_identity.jsonl")
    parser.add_argument("--baseline_results", type=str,
                       default="../results/baseline_evaluation.json")
    parser.add_argument("--output_file", type=str,
                       default="../results/ablation_results.json")
    parser.add_argument("--neuron_counts", type=int, nargs='+',
                       default=[10, 25, 50, 75, 100, 150],
                       help="List of neuron counts to test")
    parser.add_argument("--max_bbq_examples", type=int, default=None)
    parser.add_argument("--max_ppl_examples", type=int, default=1000)
    parser.add_argument("--device", type=str, default=None)
    
    args = parser.parse_args()
    
    device = args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    
    print("="*80)
    print("ABLATION STUDY: Neuron Editing")
    print("="*80)
    print(f"Model: {args.model_name}")
    print(f"Device: {device}")
    print(f"Testing neuron counts: {args.neuron_counts}")
    print("="*80)
    
    # Load baseline results
    print("\nLoading baseline results...")
    with open(args.baseline_results, 'r') as f:
        baseline_results = json.load(f)
    print("✓ Baseline loaded")
    print(f"  Baseline Bias: {baseline_results['bbq_bias']['bias_percent']:.2f}%")
    print(f"  Baseline PPL: {baseline_results['perplexity']['perplexity']:.2f}")
    
    # Load model
    print("\nLoading model...")
    tokenizer = GPT2TokenizerFast.from_pretrained(args.model_name)
    model = GPT2LMHeadModel.from_pretrained(args.model_name)
    model.to(device)
    model.eval()
    print("✓ Model loaded")
    
    # Run ablation
    ablation_results = run_ablation(
        model, tokenizer, device,
        args.aggregated_json, args.bbq_path,
        args.neuron_counts,
        args.max_bbq_examples,
        args.max_ppl_examples
    )
    
    # Compute relative changes
    compute_relative_changes(baseline_results, ablation_results)
    
    # Print comparison table
    print_comparison_table(baseline_results, ablation_results)
    
    # Save results
    output_data = {
        'baseline': baseline_results,
        'ablation_results': ablation_results,
        'neuron_counts_tested': args.neuron_counts
    }
    
    with open(args.output_file, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"\n✓ Results saved to: {args.output_file}")
    print("="*80)


if __name__ == "__main__":
    main()
