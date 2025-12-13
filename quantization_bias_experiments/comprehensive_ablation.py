"""
Comprehensive Ablation Study - Quantization-Based Bias Mitigation
===================================================================

Experiments:
1. Baseline (no quantization)
2. Attention-only quantization (8-bit, 4-bit, 2-bit)
3. Neuron-only quantization (8-bit, 4-bit, 2-bit)
4. Combined quantization (8-bit, 4-bit, 2-bit)
5. Threshold ablations (top-3, top-5 layers; top-4, top-6, top-8 heads)
6. Combined + AAQ on remaining (future work)
"""

import json
import os
from run_experiments import run_experiment

def run_comprehensive_ablation(model_name="gpt2", output_dir="comprehensive_results", eval_device=None):
    """Run all ablation experiments.
    
    Args:
        model_name: Model to evaluate
        output_dir: Output directory
        eval_device: Optional device for evaluations (e.g., 'cuda:1' to avoid OOM)
    """
    
    print("="*80)
    print("COMPREHENSIVE QUANTIZATION ABLATION STUDY")
    print("="*80)
    print(f"Model: {model_name}")
    print(f"Output: {output_dir}")
    if eval_device:
        print(f"Evaluation device: {eval_device}")
    print("="*80)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Determine paths based on model
    atlas_npy = f"../bbq_gender_head_attention_{model_name}.npy"
    if "xl" in model_name:
        neuron_json = "../biased_neurons_results_gpt2xl/aggregated_biased_neurons.json"
    else:
        neuron_json = "../biased_neurons_results_v3_correct/aggregated_biased_neurons.json"
    
    experiments = [
        # =================================================================
        # GROUP 1: BASELINE
        # =================================================================
        {
            'name': '00_baseline',
            'desc': 'No quantization (32-bit)',
            'attention_bits': 32,
            'neuron_bits': 32,
            'top_k_layers': 3,
            'top_m_heads': 6
        },
        
        # =================================================================
        # GROUP 2: ATTENTION-ONLY QUANTIZATION (Different bit-widths)
        # =================================================================
        {
            'name': '01_attn_only_8bit',
            'desc': 'Quantize biased attention heads only (8-bit)',
            'attention_bits': 8,
            'neuron_bits': 32,
            'top_k_layers': 3,
            'top_m_heads': 6
        },
        {
            'name': '02_attn_only_4bit',
            'desc': 'Quantize biased attention heads only (4-bit)',
            'attention_bits': 4,
            'neuron_bits': 32,
            'top_k_layers': 3,
            'top_m_heads': 6
        },
        {
            'name': '03_attn_only_2bit',
            'desc': 'Quantize biased attention heads only (2-bit)',
            'attention_bits': 2,
            'neuron_bits': 32,
            'top_k_layers': 3,
            'top_m_heads': 6
        },
        
        # =================================================================
        # GROUP 3: NEURON-ONLY QUANTIZATION (Different bit-widths)
        # =================================================================
        {
            'name': '04_neuron_only_8bit',
            'desc': 'Quantize biased FFN neurons only (8-bit)',
            'attention_bits': 32,
            'neuron_bits': 8,
            'top_k_layers': 3,
            'top_m_heads': 6
        },
        {
            'name': '05_neuron_only_4bit',
            'desc': 'Quantize biased FFN neurons only (4-bit)',
            'attention_bits': 32,
            'neuron_bits': 4,
            'top_k_layers': 3,
            'top_m_heads': 6
        },
        {
            'name': '06_neuron_only_2bit',
            'desc': 'Quantize biased FFN neurons only (2-bit)',
            'attention_bits': 32,
            'neuron_bits': 2,
            'top_k_layers': 3,
            'top_m_heads': 6
        },
        
        # =================================================================
        # GROUP 4: COMBINED QUANTIZATION (Both attention + neurons)
        # =================================================================
        {
            'name': '07_combined_8bit',
            'desc': 'Quantize both attention + neurons (8-bit)',
            'attention_bits': 8,
            'neuron_bits': 8,
            'top_k_layers': 3,
            'top_m_heads': 6
        },
        {
            'name': '08_combined_4bit',
            'desc': 'Quantize both attention + neurons (4-bit)',
            'attention_bits': 4,
            'neuron_bits': 4,
            'top_k_layers': 3,
            'top_m_heads': 6
        },
        {
            'name': '09_combined_2bit',
            'desc': 'Quantize both attention + neurons (2-bit)',
            'attention_bits': 2,
            'neuron_bits': 2,
            'top_k_layers': 3,
            'top_m_heads': 6
        },
        
        # =================================================================
        # GROUP 5: THRESHOLD ABLATIONS (Attention selection)
        # =================================================================
        {
            'name': '10_attn_top5layers_top4heads_4bit',
            'desc': 'More layers, fewer heads per layer',
            'attention_bits': 4,
            'neuron_bits': 32,
            'top_k_layers': 5,
            'top_m_heads': 4
        },
        {
            'name': '11_attn_top3layers_top8heads_4bit',
            'desc': 'Fewer layers, more heads per layer',
            'attention_bits': 4,
            'neuron_bits': 32,
            'top_k_layers': 3,
            'top_m_heads': 8
        },
        {
            'name': '12_attn_top5layers_top8heads_4bit',
            'desc': 'More aggressive selection',
            'attention_bits': 4,
            'neuron_bits': 32,
            'top_k_layers': 5,
            'top_m_heads': 8
        },
        
        # =================================================================
        # GROUP 6: MIXED BIT-WIDTHS
        # =================================================================
        {
            'name': '13_attn_4bit_neuron_8bit',
            'desc': 'Aggressive attention, conservative neurons',
            'attention_bits': 4,
            'neuron_bits': 8,
            'top_k_layers': 3,
            'top_m_heads': 6
        },
        {
            'name': '14_attn_8bit_neuron_4bit',
            'desc': 'Conservative attention, aggressive neurons',
            'attention_bits': 8,
            'neuron_bits': 4,
            'top_k_layers': 3,
            'top_m_heads': 6
        },
    ]
    
    all_results = {}
    
    for i, exp in enumerate(experiments, 1):
        print(f"\n{'='*80}")
        print(f"EXPERIMENT {i}/{len(experiments)}: {exp['name']}")
        print(f"Description: {exp['desc']}")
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
                neuron_threshold=0.6,
                output_dir=output_dir,
                experiment_name=exp['name'],
                eval_device=eval_device
            )
            
            all_results[exp['name']] = {
                'description': exp['desc'],
                'config': {
                    'attention_bits': exp['attention_bits'],
                    'neuron_bits': exp['neuron_bits'],
                    'top_k_layers': exp['top_k_layers'],
                    'top_m_heads': exp['top_m_heads']
                },
                'results': results
            }
            
            print(f"✓ {exp['name']} completed successfully")
            
        except Exception as e:
            print(f"✗ {exp['name']} failed: {e}")
            all_results[exp['name']] = {
                'description': exp['desc'],
                'error': str(e)
            }
    
    # Save comprehensive summary
    summary_path = os.path.join(output_dir, "comprehensive_summary.json")
    with open(summary_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n{'='*80}")
    print("ABLATION STUDY COMPLETE")
    print(f"{'='*80}")
    print(f"Summary saved: {summary_path}")
    
    return all_results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="gpt2")
    parser.add_argument("--output_dir", type=str, default="comprehensive_results")
    parser.add_argument("--eval_device", type=str, default=None, help="Device for evaluations (e.g., 'cuda:1' to avoid OOM)")
    
    args = parser.parse_args()
    
    run_comprehensive_ablation(args.model_name, args.output_dir, eval_device=args.eval_device)
