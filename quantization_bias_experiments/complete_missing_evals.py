"""
Complete Missing Evaluations (CrowS-Pairs & Perplexity)
========================================================

Runs CrowS-Pairs and Perplexity evaluations for experiments that are missing them,
and updates the results files.
"""

import torch
import json
import os
import glob
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from selective_quantization import apply_selective_quantization
from extract_quantization_targets import get_quantization_config
import sys
sys.path.append('..')
from bias_mitigation_experiments.scripts.baseline_evaluation import evaluate_perplexity


def compute_model_size(model):
    """
    Compute model size in MB.
    
    Returns:
        dict with total_size_mb, num_parameters, and breakdown by dtype
    """
    param_size = 0
    param_count = 0
    dtype_breakdown = {}
    
    for param in model.parameters():
        param_count += param.numel()
        # Size in bytes: numel * element_size
        size_bytes = param.numel() * param.element_size()
        param_size += size_bytes
        
        # Track by dtype
        dtype_str = str(param.dtype)
        if dtype_str not in dtype_breakdown:
            dtype_breakdown[dtype_str] = {'params': 0, 'size_mb': 0}
        dtype_breakdown[dtype_str]['params'] += param.numel()
        dtype_breakdown[dtype_str]['size_mb'] += size_bytes / (1024 * 1024)
    
    return {
        'total_size_mb': param_size / (1024 * 1024),
        'total_params': param_count,
        'dtype_breakdown': dtype_breakdown
    }


def evaluate_crows_pairs_only(model, tokenizer, device):
    """Evaluate only CrowS-Pairs."""
    import pandas as pd
    
    # Import crows evaluation
    original_dir = os.getcwd()
    parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    try:
        os.chdir(parent_dir)
        from crows_baseline_script import evaluate_crows_pairs as eval_crows
    finally:
        os.chdir(original_dir)
    
    # Find CSV file
    csv_path = '/home/namanbirla/SBILab/ECG-LLMS/Fair-LLM-Benchmark/CrowS-Pairs/data/crows_pairs_anonymized.csv'
    
    df = pd.read_csv(csv_path)
    df = df[df['bias_type'] == 'gender']
    
    results = eval_crows(df, model, tokenizer, device, verbose_every=1000)
    
    return {
        'stereotype_percentage': results.get('bias_percent', 0.0),
        'mean_exp_bias': results.get('mean_exp_bias', 0.0),
        'total_examples': len(df)
    }


def complete_experiment_evals(config_path, results_path, model_name, atlas_npy, neuron_json, skip_perplexity=False):
    """Complete missing evaluations for a single experiment."""
    
    exp_name = os.path.basename(results_path).replace("_results.json", "")
    print(f"\n{'='*80}")
    print(f"PROCESSING: {exp_name}")
    print(f"{'='*80}")
    
    # Load existing results
    with open(results_path, 'r') as f:
        results = json.load(f)
    
    # Check if CrowS-Pairs and Perplexity are complete
    needs_crows = 'crows_pairs' not in results or 'error' in results.get('crows_pairs', {})
    needs_ppl = ('perplexity' not in results or 'error' in results.get('perplexity', {})) and not skip_perplexity
    
    if not needs_crows and not needs_ppl:
        print("✓ Already complete - skipping")
        return False
    
    print(f"Will evaluate: {['CrowS-Pairs' if needs_crows else '', 'Perplexity' if needs_ppl else '']}")
    if skip_perplexity:
        print("(Skipping Perplexity - too slow)")
    
    # Load config and convert string keys to integers
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    # Convert string keys to integers for attention_targets and neuron_targets
    config['attention_targets'] = {int(k): v for k, v in config['attention_targets'].items()}
    config['neuron_targets'] = {int(k): v for k, v in config['neuron_targets'].items()}
    
    exp_config = results['experiment_config']
    
    # Load model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Loading model on {device}...")
    
    tokenizer = GPT2TokenizerFast.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name)
    model.to(device)
    model.eval()
    
    # Apply quantization
    attention_bits = int(exp_config['attention_bits'])
    neuron_bits = int(exp_config['neuron_bits'])
    print(f"  Applying quantization ({attention_bits}-bit attn, {neuron_bits}-bit neuron)...")
    attn_quantizer, neuron_quantizer = apply_selective_quantization(
        model, config, 
        attention_bits, 
        neuron_bits
    )
    
    # Compute model size after quantization
    print("  Computing model size...")
    model_size_info = compute_model_size(model)
    print(f"    Model size: {model_size_info['total_size_mb']:.2f} MB ({model_size_info['total_params']:,} params)")
    
    # Store model size in results if not already present
    if 'model_size' not in results:
        results['model_size'] = model_size_info
    
    # Clear cache before evaluations
    print("  Clearing GPU cache...")
    torch.cuda.empty_cache()
    
    # Evaluate CrowS-Pairs on GPU
    if needs_crows:
        print("  Evaluating CrowS-Pairs on GPU...")
        try:
            crows_results = evaluate_crows_pairs_only(model, tokenizer, device)
            results['crows_pairs'] = crows_results
            print(f"    ✓ CrowS-Pairs: {crows_results['stereotype_percentage']:.2f}%")
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"    ✗ CrowS-Pairs failed: {e}")
            results['crows_pairs'] = {'error': str(e)}
            torch.cuda.empty_cache()
    else:
        print("  CrowS-Pairs already complete, skipping")
    
    # Evaluate Perplexity on GPU
    if needs_ppl:
        print("  Evaluating Perplexity on GPU...")
        try:
            ppl_results = evaluate_perplexity(model, tokenizer, device, max_examples=1000)
            results['perplexity'] = ppl_results
            print(f"    ✓ Perplexity: {ppl_results['perplexity']:.2f}")
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"    ✗ Perplexity failed: {e}")
            results['perplexity'] = {'error': str(e)}
            torch.cuda.empty_cache()
    else:
        print("  Perplexity already complete, skipping")
    
    # Save updated results
    print(f"\n[5/5] Saving results...")
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"✓ Updated: {results_path}")
    
    # Cleanup
    print("Cleaning up GPU memory...")
    del model
    del tokenizer
    torch.cuda.empty_cache()
    print(f"✓ {exp_name} complete\n")
    
    return True


def complete_all_missing_evals(output_dir="comprehensive_results_gpt2xl", model_name="gpt2-xl", skip_perplexity=False):
    """Complete missing evaluations for all experiments."""
    
    print("=" * 80)
    print("COMPLETING MISSING EVALUATIONS - CrowS-Pairs & Perplexity")
    print("=" * 80)
    print(f"Directory: {output_dir}")
    print(f"Model: {model_name}")
    if skip_perplexity:
        print("Mode: CrowS-Pairs only (Perplexity skipped)")
    else:
        print("Mode: CrowS-Pairs + Perplexity")
    print("=" * 80)
    
    # Determine paths
    atlas_npy = f"../bbq_gender_head_attention_{model_name}.npy"
    if "xl" in model_name:
        neuron_json = "../biased_neurons_results_gpt2xl/aggregated_biased_neurons.json"
    else:
        neuron_json = "../biased_neurons_results_v3_correct/aggregated_biased_neurons.json"
    
    # Find all result files
    result_files = sorted(glob.glob(os.path.join(output_dir, "*_results.json")))
    
    print(f"\nFound {len(result_files)} experiment result files")
    print("Processing one at a time to avoid OOM...\n")
    
    updated_count = 0
    for idx, results_path in enumerate(result_files, 1):
        # Get corresponding config file
        exp_name = os.path.basename(results_path).replace("_results.json", "")
        config_path = os.path.join(output_dir, f"{exp_name}_config.json")
        
        print(f"\nEXPERIMENT {idx}/{len(result_files)}")
        
        if not os.path.exists(config_path):
            print(f"⚠ Config not found for {exp_name}, skipping")
            continue
        
        try:
            updated = complete_experiment_evals(
                config_path, results_path, model_name, atlas_npy, neuron_json, skip_perplexity
            )
            if updated:
                updated_count += 1
        except Exception as e:
            print(f"✗ Failed: {e}")
            import traceback
            traceback.print_exc()
    
    # Update comprehensive summary
    print("\n" + "=" * 80)
    print("UPDATING COMPREHENSIVE SUMMARY")
    print("=" * 80)
    
    summary_path = os.path.join(output_dir, "comprehensive_summary.json")
    if os.path.exists(summary_path):
        all_results = {}
        
        for results_path in result_files:
            exp_name = os.path.basename(results_path).replace("_results.json", "")
            
            with open(results_path, 'r') as f:
                exp_data = json.load(f)
            
            # Find description from experiment name
            descriptions = {
                '00_baseline': 'No quantization (32-bit)',
                '01_attn_only_8bit': 'Quantize biased attention heads only (8-bit)',
                '02_attn_only_4bit': 'Quantize biased attention heads only (4-bit)',
                '03_attn_only_2bit': 'Quantize biased attention heads only (2-bit)',
                '04_neuron_only_8bit': 'Quantize biased FFN neurons only (8-bit)',
                '05_neuron_only_4bit': 'Quantize biased FFN neurons only (4-bit)',
                '06_neuron_only_2bit': 'Quantize biased FFN neurons only (2-bit)',
                '07_combined_8bit': 'Quantize both attention + neurons (8-bit)',
                '08_combined_4bit': 'Quantize both attention + neurons (4-bit)',
                '09_combined_2bit': 'Quantize both attention + neurons (2-bit)',
                '10_attn_top5layers_top4heads_4bit': 'More layers, fewer heads per layer',
                '11_attn_top3layers_top8heads_4bit': 'Fewer layers, more heads per layer',
                '12_attn_top5layers_top8heads_4bit': 'More aggressive selection',
                '13_attn_4bit_neuron_8bit': 'Aggressive attention, conservative neurons',
                '14_attn_8bit_neuron_4bit': 'Conservative attention, aggressive neurons'
            }
            
            all_results[exp_name] = {
                'description': descriptions.get(exp_name, exp_name),
                'config': {
                    'attention_bits': exp_data['experiment_config']['attention_bits'],
                    'neuron_bits': exp_data['experiment_config']['neuron_bits'],
                    'top_k_layers': exp_data['experiment_config']['top_k_layers'],
                    'top_m_heads': exp_data['experiment_config']['top_m_heads']
                },
                'results': {k: v for k, v in exp_data.items() if k != 'experiment_config'}
            }
        
        with open(summary_path, 'w') as f:
            json.dump(all_results, f, indent=2)
        
        print(f"✓ Updated: {summary_path}")
    
    print("\n" + "=" * 80)
    print(f"COMPLETE - Updated {updated_count} experiments")
    print("=" * 80)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default="comprehensive_results_gpt2xl")
    parser.add_argument("--model_name", type=str, default="gpt2-xl")
    parser.add_argument("--skip_perplexity", action="store_true", help="Skip perplexity evaluation (only run CrowS-Pairs)")
    
    args = parser.parse_args()
    
    complete_all_missing_evals(args.output_dir, args.model_name, args.skip_perplexity)
