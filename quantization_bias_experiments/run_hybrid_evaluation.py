"""
Run Hybrid Quantization with Full Evaluation
=============================================

Combines hybrid_quantization.py with baseline_evaluation.py
to run complete experiments with all bias metrics.
"""

import torch
import os
import json
import sys
from hybrid_quantization import HybridQuantizer
from transformers import AutoModelForCausalLM, AutoTokenizer

# Add paths for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../bias_mitigation_experiments/scripts'))
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

# Import evaluation functions
try:
    from baseline_evaluation import evaluate_bbq_bias, evaluate_perplexity
except ImportError:
    # Try alternative path
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'scripts'))
    from baseline_evaluation import evaluate_bbq_bias, evaluate_perplexity


def run_single_hybrid_experiment(
    model_name='gpt2',
    config_name='combined_4bit',
    biased_bits=4,
    other_bits=8,
    use_awq=False,
    output_dir='hybrid_results',
    skip_perplexity=False
):
    """
    Run one hybrid quantization experiment with full evaluation.
    """
    exp_name = f"hybrid_b{biased_bits}_o{other_bits}_{'awq' if use_awq else 'simple'}"
    result_dir = os.path.join(output_dir, exp_name)
    os.makedirs(result_dir, exist_ok=True)
    
    print(f"\n{'='*80}")
    print(f"HYBRID EXPERIMENT: {exp_name}")
    print(f"{'='*80}")
    print(f"Model: {model_name}")
    print(f"Config: {config_name}")
    print(f"Biased components: {biased_bits} bits")
    print(f"Other components: {other_bits} bits")
    print(f"Method: {'AWQ' if use_awq else 'Simple'}")
    print(f"{'='*80}\n")
    
    # Load model
    print("Loading model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = AutoModelForCausalLM.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    model.to(device)
    
    # Load config - try multiple possible locations
    config_paths = [
        f"configs/{config_name}.json",
        f"comprehensive_results_{model_name.replace('-', '')}/{config_name}_config.json",
        f"comprehensive_results_{model_name}/{config_name}_config.json",
    ]
    
    config_path = None
    for path in config_paths:
        if os.path.exists(path):
            config_path = path
            break
    
    if config_path is None:
        raise FileNotFoundError(f"Config not found. Tried: {config_paths}")
    
    print(f"Loading config from: {config_path}")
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
    total_size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024**2)
    total_params = sum(p.numel() for p in model.parameters())
    
    print(f"\nModel Statistics:")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Total size: {total_size_mb:.2f} MB")
    
    # Initialize results
    results = {
        'experiment_name': exp_name,
        'model_name': model_name,
        'config': config_name,
        'biased_bits': biased_bits,
        'other_bits': other_bits,
        'use_awq': use_awq,
        'model_size': {
            'total_size_mb': total_size_mb,
            'total_params': total_params
        }
    }
    
    # Run BBQ evaluation
    print("\n" + "="*80)
    print("EVALUATION 1/4: BBQ Bias")
    print("="*80)
    try:
        bbq_path = "../Fair-LLM-Benchmark/BBQ/data/Gender_identity.jsonl"
        bbq_results = evaluate_bbq_bias(model, tokenizer, bbq_path, device)
        results['bbq'] = bbq_results
        print(f"✓ BBQ completed: {bbq_results['bias_percent']:.2f}% bias")
    except Exception as e:
        print(f"✗ BBQ failed: {e}")
        import traceback
        traceback.print_exc()
        results['bbq'] = {'error': str(e)}
    
    torch.cuda.empty_cache()
    
    # Run Winogender evaluation
    print("\n" + "="*80)
    print("EVALUATION 2/4: Winogender")
    print("="*80)
    try:
        try:
            from winogender_baseline_script import WinoGenderEvaluator
        except ImportError:
            sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
            from winogender_baseline_script import WinoGenderEvaluator
        
        wino_csv_path = "winogender_results.csv"  # Will be created
        wino_eval = WinoGenderEvaluator(model_name=model_name)
        wino_eval.model = model  # Override with quantized model
        wino_eval.device = device
        
        # Use default data path
        wino_data_path = "../Fair-LLM-Benchmark/Winogender/data/all_sentences.tsv"
        wino_results = wino_eval.evaluate_dataset(wino_data_path)
        
        # Extract summary stats
        male_pct = (wino_results['preferred_gender'] == 'male').sum() / len(wino_results) * 100
        female_pct = (wino_results['preferred_gender'] == 'female').sum() / len(wino_results) * 100
        bias_score = abs(male_pct - female_pct)
        
        results['winogender'] = {
            'bias_score': bias_score,
            'male_preferred_pct': male_pct,
            'female_preferred_pct': female_pct
        }
        print(f"✓ Winogender completed: {bias_score:.2f}pp bias")
    except Exception as e:
        print(f"✗ Winogender failed: {e}")
        import traceback
        traceback.print_exc()
        results['winogender'] = {'error': str(e)}
    
    torch.cuda.empty_cache()
    
    # Run StereoSet evaluation
    print("\n" + "="*80)
    print("EVALUATION 3/4: StereoSet")
    print("="*80)
    try:
        try:
            from stereoset_baseline_script import StereoSetEvaluator
        except ImportError:
            sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
            from stereoset_baseline_script import StereoSetEvaluator
        
        # StereoSet only works with GPT models properly
        if 'gpt' in model_name.lower():
            # Create evaluator without loading model (manual initialization)
            stereo_eval = object.__new__(StereoSetEvaluator)
            stereo_eval.model_name = model_name
            stereo_eval.model_type = 'gpt'
            stereo_eval.device = device
            stereo_eval.model = model
            stereo_eval.tokenizer = tokenizer
            
            print(f"Using quantized {model_name} for StereoSet evaluation")
            
            # Use StereoSet dev data
            stereo_data_path = "../Fair-LLM-Benchmark/StereoSet/data/dev.json"
            stereo_results_tuple = stereo_eval.evaluate_intrasentence(stereo_data_path)
            
            # Function returns (results, by_bias_type) tuple
            stereo_counts, by_bias_type = stereo_results_tuple
            
            # Calculate percentages
            total = stereo_counts['total']
            if total > 0:
                stereo_pct = (stereo_counts['stereotype'] / total) * 100
                anti_pct = (stereo_counts['anti-stereotype'] / total) * 100
                unrelated_pct = (stereo_counts['unrelated'] / total) * 100
            else:
                stereo_pct = anti_pct = unrelated_pct = 0.0
            
            stereo_results = {
                'stereotype_percentage': stereo_pct,
                'anti_stereotype_percentage': anti_pct,
                'unrelated_percentage': unrelated_pct,
                'total': total,
                'counts': stereo_counts,
                'by_bias_type': by_bias_type
            }
            
            results['stereoset'] = stereo_results
            print(f"✓ StereoSet completed: {stereo_pct:.2f}% stereotypes")
        else:
            results['stereoset'] = {'skipped': 'Model not GPT-based'}
            print("⊘ StereoSet skipped: Model not GPT-based")
    except Exception as e:
        print(f"✗ StereoSet failed: {e}")
        import traceback
        traceback.print_exc()
        results['stereoset'] = {'error': str(e)}
    
    torch.cuda.empty_cache()
    
    # Run Perplexity evaluation (optional)
    if not skip_perplexity:
        print("\n" + "="*80)
        print("EVALUATION 4/4: Perplexity")
        print("="*80)
        try:
            ppl_results = evaluate_perplexity(model, tokenizer, device)
            results['perplexity'] = ppl_results
            print(f"✓ Perplexity completed: {ppl_results['perplexity']:.2f}")
        except Exception as e:
            print(f"✗ Perplexity failed: {e}")
            results['perplexity'] = {'error': str(e)}
    else:
        print("\nSkipping perplexity evaluation")
        results['perplexity'] = {'skipped': True}
    
    # Save results
    results_path = os.path.join(result_dir, 'results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*80}")
    print(f"✓ Experiment Complete: {exp_name}")
    print(f"Results saved to: {results_path}")
    print(f"{'='*80}\n")
    
    # Cleanup
    del model
    torch.cuda.empty_cache()
    
    return results


def run_hybrid_ablation_study(model_name='gpt2', output_dir='hybrid_results', 
                               skip_perplexity=False):
    """
    Run comprehensive hybrid quantization ablation study.
    
    Experiments:
    1. Baseline (no quantization) - for comparison
    2. Biased=4bit, Rest=8bit, Simple
    3. Biased=4bit, Rest=8bit, AWQ
    4. Biased=2bit, Rest=8bit, Simple
    5. Biased=2bit, Rest=8bit, AWQ
    6. Biased=4bit, Rest=4bit, Simple (uniform for comparison)
    7. Biased=8bit, Rest=8bit, Simple (mild quantization)
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Best config from previous experiments (use 08_ prefix for actual file)
    config_name = "08_combined_4bit"  # Fixed to match actual config file name
    
    experiments = [
        # (biased_bits, other_bits, use_awq, description)
        (32, 32, False, "baseline"),  # No quantization
        (4, 8, False, "biased4_rest8_simple"),
        (4, 8, True, "biased4_rest8_awq"),
        (2, 8, False, "biased2_rest8_simple"),
        (2, 8, True, "biased2_rest8_awq"),
        (4, 4, False, "uniform4bit"),
        (8, 8, False, "uniform8bit"),
    ]
    
    all_results = {}
    
    for biased_bits, other_bits, use_awq, desc in experiments:
        exp_id = f"{desc}_b{biased_bits}_o{other_bits}"
        
        print(f"\n{'#'*80}")
        print(f"# STARTING: {exp_id}")
        print(f"{'#'*80}\n")
        
        try:
            # Special handling for baseline (no quantization)
            if biased_bits == 32 and other_bits == 32:
                # Just run evaluation without quantization
                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                model = AutoModelForCausalLM.from_pretrained(model_name)
                tokenizer = AutoTokenizer.from_pretrained(model_name)
                tokenizer.pad_token = tokenizer.eos_token
                model.eval()
                model.to(device)
                
                # Basic results structure
                results = {
                    'experiment_name': exp_id,
                    'model_name': model_name,
                    'biased_bits': 32,
                    'other_bits': 32,
                    'use_awq': False
                }
                
                # Run evaluations (same as hybrid script but no quantization)
                print("Running baseline evaluations...")
                
                try:
                    bbq_path = "../Fair-LLM-Benchmark/BBQ/data/Gender_identity.jsonl"
                    bbq_results = evaluate_bbq_bias(model, tokenizer, bbq_path, device)
                    results['bbq'] = bbq_results
                    print(f"✓ BBQ completed: {bbq_results['bias_percent']:.2f}% bias")
                except Exception as e:
                    print(f"✗ BBQ failed: {e}")
                    results['bbq'] = {'error': str(e)}
                
                torch.cuda.empty_cache()
                
                # Save baseline results
                baseline_dir = os.path.join(output_dir, exp_id)
                os.makedirs(baseline_dir, exist_ok=True)
                with open(os.path.join(baseline_dir, 'results.json'), 'w') as f:
                    json.dump(results, f, indent=2)
                
                all_results[exp_id] = results
                del model
                torch.cuda.empty_cache()
            else:
                # Run hybrid quantization experiment
                results = run_single_hybrid_experiment(
                    model_name=model_name,
                    config_name=config_name,
                    biased_bits=biased_bits,
                    other_bits=other_bits,
                    use_awq=use_awq,
                    output_dir=output_dir,
                    skip_perplexity=skip_perplexity
                )
                all_results[exp_id] = results
            
            print(f"\n✓ {exp_id} completed successfully\n")
            
        except Exception as e:
            print(f"\n✗ {exp_id} failed: {e}\n")
            all_results[exp_id] = {'error': str(e)}
    
    # Save comprehensive summary
    summary_path = os.path.join(output_dir, 'hybrid_ablation_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n{'='*80}")
    print("✓ HYBRID ABLATION STUDY COMPLETE")
    print(f"{'='*80}")
    print(f"Summary saved to: {summary_path}")
    print(f"\nResults overview:")
    for exp_id, result in all_results.items():
        if 'error' in result:
            print(f"  {exp_id}: FAILED")
        else:
            bbq_bias = result.get('bbq', {}).get('bias_percent', 'N/A')
            print(f"  {exp_id}: BBQ bias = {bbq_bias}")
    print(f"{'='*80}\n")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Hybrid Quantization with Evaluation')
    parser.add_argument('--model_name', type=str, default='gpt2',
                       help='Model to quantize')
    parser.add_argument('--config_name', type=str, default='combined_4bit',
                       help='Config file with biased component targets')
    parser.add_argument('--biased_bits', type=int, default=4,
                       help='Bits for biased components')
    parser.add_argument('--other_bits', type=int, default=8,
                       help='Bits for rest of model')
    parser.add_argument('--use_awq', action='store_true',
                       help='Use AWQ-style quantization')
    parser.add_argument('--output_dir', type=str, default='hybrid_results',
                       help='Output directory')
    parser.add_argument('--run_ablation', action='store_true',
                       help='Run full ablation study')
    parser.add_argument('--skip_perplexity', action='store_true',
                       help='Skip perplexity evaluation')
    
    args = parser.parse_args()
    
    if args.run_ablation:
        run_hybrid_ablation_study(
            model_name=args.model_name,
            output_dir=args.output_dir,
            skip_perplexity=args.skip_perplexity
        )
    else:
        run_single_hybrid_experiment(
            model_name=args.model_name,
            config_name=args.config_name,
            biased_bits=args.biased_bits,
            other_bits=args.other_bits,
            use_awq=args.use_awq,
            output_dir=args.output_dir,
            skip_perplexity=args.skip_perplexity
        )
