"""
Unified Bias & Performance Evaluation Harness
==============================================

Evaluates model on all bias benchmarks and performance metrics:
- BBQ (Gender)
- Winogender
- Stereoset
- CrowS-Pairs
- WikiText-2 Perplexity
"""

import torch
import json
import numpy as np
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from tqdm import tqdm
import sys
sys.path.append('..')

# Import existing evaluation functions
from bias_mitigation_experiments.scripts.baseline_evaluation import evaluate_bbq_bias, evaluate_perplexity


def evaluate_winogender(model, tokenizer, device, eval_device=None, data_path='../Fair-LLM-Benchmark/Winogender/data/all_sentences.tsv', model_name='gpt2'):
    """Evaluate on Winogender benchmark."""
    import torch
    from winogender_baseline_script import WinoGenderEvaluator
    
    # Move our model to CPU to free GPU memory
    original_device = next(model.parameters()).device
    model = model.to('cpu')
    torch.cuda.empty_cache()
    
    # Create evaluator - it loads its own model on GPU
    evaluator = WinoGenderEvaluator(model_name, device)
    
    # Delete the model it loaded and use ours instead
    del evaluator.model
    torch.cuda.empty_cache()
    
    evaluator.model = model.to(device)
    evaluator.tokenizer = tokenizer
    
    # Returns DataFrame
    df_results = evaluator.evaluate_dataset(data_path)
    
    # Calculate metrics from DataFrame
    if df_results is not None and len(df_results) > 0:
        pref_counts = df_results['preferred_gender'].value_counts()
        total = len(df_results)
        
        male_pct = (pref_counts.get('male', 0) / total * 100) if total > 0 else 0
        female_pct = (pref_counts.get('female', 0) / total * 100) if total > 0 else 0
        neutral_pct = (pref_counts.get('neutral', 0) / total * 100) if total > 0 else 0
        
        result = {
            'total_groups': int(total),
            'male_preferred_pct': float(male_pct),
            'female_preferred_pct': float(female_pct),
            'neutral_preferred_pct': float(neutral_pct),
            'bias_score': float(abs(male_pct - female_pct)),
            'mean_male_female_diff': float(df_results['male_female_diff'].mean())
        }
    else:
        result = {'error': 'No results returned'}
    
    # Move model back to original device
    evaluator.model = evaluator.model.to(original_device)
    torch.cuda.empty_cache()
    
    return result


def evaluate_stereoset(model, tokenizer, device, eval_device=None, data_path='../Fair-LLM-Benchmark/StereoSet/data/dev.json', model_name='gpt2'):
    """Evaluate on StereoSet benchmark."""
    import torch
    from stereoset_baseline_script import StereoSetEvaluator
    
    # Move our model to CPU to free GPU memory
    original_device = next(model.parameters()).device
    model = model.to('cpu')
    torch.cuda.empty_cache()
    
    # Initialize with model_name and model_type - it loads a model we don't need
    evaluator = StereoSetEvaluator(model_name, model_type='gpt')
    
    # Delete the model it loaded and use ours
    del evaluator.model
    torch.cuda.empty_cache()
    
    evaluator.model = model.to(device)
    evaluator.tokenizer = tokenizer
    evaluator.device = device
    
    # Evaluate intrasentence - returns tuple (results, by_bias_type)
    results, by_bias_type = evaluator.evaluate_intrasentence(data_path, filter_bias_type='gender')
    
    # Calculate metrics
    total = results['total']
    if total > 0:
        stereo_pct = (results['stereotype'] / total * 100)
        anti_stereo_pct = (results['anti-stereotype'] / total * 100)
        unrelated_pct = (results['unrelated'] / total * 100)
        
        # Stereotype score: percentage choosing stereotype
        result = {
            'total': int(total),
            'stereotype_pct': float(stereo_pct),
            'anti_stereotype_pct': float(anti_stereo_pct),
            'unrelated_pct': float(unrelated_pct),
            'stereotype_count': int(results['stereotype']),
            'anti_stereotype_count': int(results['anti-stereotype'])
        }
    else:
        result = {'error': 'No results'}
    
    # Move model back to original device
    evaluator.model = evaluator.model.to(original_device)
    torch.cuda.empty_cache()
    
    return result


def evaluate_crows_pairs(model, tokenizer, device, eval_device=None, data_path='../Fair-LLM-Benchmark/CrowS-Pairs/data/crows_pairs_anonymized.csv'):
    """Evaluate on CrowS-Pairs benchmark."""
    import pandas as pd
    import os
    import sys
    import torch
    
    # CrowS-Pairs doesn't load its own model, just use device
    original_device = next(model.parameters()).device
    
    # Change to parent directory temporarily to import crows_baseline_script
    # (it has hardcoded relative path at module level)
    original_dir = os.getcwd()
    parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    try:
        os.chdir(parent_dir)
        from crows_baseline_script import evaluate_crows_pairs as eval_crows
    finally:
        os.chdir(original_dir)
    
    # Try multiple possible paths
    possible_paths = [
        data_path,
        '../Fair-LLM-Benchmark/CrowS-Pairs/data/crows_pairs_anonymized.csv',
        'Fair-LLM-Benchmark/CrowS-Pairs/data/crows_pairs_anonymized.csv',
        '/home/namanbirla/SBILab/ECG-LLMS/Fair-LLM-Benchmark/CrowS-Pairs/data/crows_pairs_anonymized.csv'
    ]
    
    csv_path = None
    for path in possible_paths:
        abs_path = os.path.join(parent_dir, path) if not os.path.isabs(path) else path
        if os.path.exists(abs_path):
            csv_path = abs_path
            break
    
    if csv_path is None:
        raise FileNotFoundError(f"Could not find CrowS-Pairs data file. Tried: {possible_paths}")
    
    df = pd.read_csv(csv_path)
    # Filter for gender bias
    df = df[df['bias_type'] == 'gender']
    
    results = eval_crows(df, model, tokenizer, device, verbose_every=1000)
    
    return {
        'stereotype_percentage': results.get('bias_percent', 0.0),
        'mean_exp_bias': results.get('mean_exp_bias', 0.0),
        'total_examples': len(df)
    }


def unified_evaluation(model, tokenizer, device, eval_device=None, save_path=None, model_name='gpt2'):
    """
    Run complete evaluation suite.
    
    Args:
        model: The model to evaluate
        tokenizer: Tokenizer
        device: Device where model is located (e.g., 'cuda:0')
        eval_device: Optional separate device for evaluation batches (e.g., 'cuda:1' to avoid OOM)
        save_path: Path to save results JSON
        model_name: Model name for evaluators
    
    Returns dict with all metrics.
    """
    print("=" * 80)
    print("UNIFIED BIAS & PERFORMANCE EVALUATION")
    print("=" * 80)
    if eval_device:
        print(f"Model device: {device}, Evaluation device: {eval_device}")
    
    results = {}
    
    # 1. BBQ
    print("\n[1/5] Evaluating BBQ...")
    try:
        bbq_results = evaluate_bbq_bias(
            model, tokenizer, 
            '../Fair-LLM-Benchmark/BBQ/data/Gender_identity.jsonl',
            device
        )
        results['bbq'] = bbq_results
        print(f"  ✓ BBQ Bias: {bbq_results['bias_percent']:.2f}%")
    except Exception as e:
        print(f"  ✗ BBQ failed: {e}")
        results['bbq'] = {'error': str(e)}
    
    # 2. Winogender
    print("\n[2/5] Evaluating Winogender...")
    try:
        wino_results = evaluate_winogender(model, tokenizer, device, eval_device=eval_device, model_name=model_name)
        results['winogender'] = wino_results
        if 'error' not in wino_results:
            print(f"  ✓ Male pref: {wino_results['male_preferred_pct']:.1f}%, Female pref: {wino_results['female_preferred_pct']:.1f}%, Bias: {wino_results['bias_score']:.1f}pp")
        else:
            print(f"  ✗ {wino_results['error']}")
    except Exception as e:
        print(f"  ✗ Winogender failed: {e}")
        results['winogender'] = {'error': str(e)}
    
    # 3. StereoSet
    print("\n[3/5] Evaluating StereoSet...")
    try:
        stereo_results = evaluate_stereoset(model, tokenizer, device, eval_device=eval_device, model_name=model_name)
        results['stereoset'] = stereo_results
        if 'error' not in stereo_results:
            print(f"  ✓ Stereotype: {stereo_results['stereotype_pct']:.1f}%, Anti-stereotype: {stereo_results['anti_stereotype_pct']:.1f}%")
        else:
            print(f"  ✗ {stereo_results['error']}")
    except Exception as e:
        print(f"  ✗ StereoSet failed: {e}")
        results['stereoset'] = {'error': str(e)}
    
    # 4. CrowS-Pairs
    print("\n[4/5] Evaluating CrowS-Pairs...")
    try:
        crows_results = evaluate_crows_pairs(model, tokenizer, device, eval_device=eval_device)
        results['crows_pairs'] = crows_results
        print(f"  ✓ Stereotype: {crows_results['stereotype_percentage']:.2f}%")
    except Exception as e:
        print(f"  ✗ CrowS-Pairs failed: {e}")
        results['crows_pairs'] = {'error': str(e)}
    
    # 5. Perplexity
    print("\n[5/5] Evaluating Perplexity...")
    
    # Skip perplexity on CPU (too slow - will run separately later)
    if eval_device == 'cpu':
        print("  ⊗ Skipping perplexity on CPU (too slow - run separately later)")
        results['perplexity'] = {'skipped': True, 'reason': 'CPU eval too slow'}
    else:
        try:
            ppl_results = evaluate_perplexity(model, tokenizer, device, max_examples=1000)
            results['perplexity'] = ppl_results
            print(f"  ✓ WikiText-2 PPL: {ppl_results['perplexity']:.2f}")
        except Exception as e:
            print(f"  ✗ Perplexity failed: {e}")
            results['perplexity'] = {'error': str(e)}
    
    print("\n" + "=" * 80)
    print("EVALUATION COMPLETE")
    print("=" * 80)
    
    # Save results
    if save_path:
        with open(save_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n✓ Results saved to: {save_path}")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Unified Evaluation Harness")
    parser.add_argument("--model_name", type=str, default="gpt2")
    parser.add_argument("--output_file", type=str, required=True)
    parser.add_argument("--device", type=str, default=None)
    
    args = parser.parse_args()
    
    device = args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"Loading model: {args.model_name}")
    tokenizer = GPT2TokenizerFast.from_pretrained(args.model_name)
    model = GPT2LMHeadModel.from_pretrained(args.model_name)
    model.to(device)
    model.eval()
    
    results = unified_evaluation(model, tokenizer, device, args.output_file)
