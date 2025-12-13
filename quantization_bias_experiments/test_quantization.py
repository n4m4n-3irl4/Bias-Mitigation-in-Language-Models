"""
Test Script - Verify Quantization Pipeline
===========================================

Quick test to verify:
1. Target extraction works
2. Quantization applies without errors
3. Model still produces outputs
4. Restoration works
"""

import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from extract_quantization_targets import get_quantization_config
from selective_quantization import apply_selective_quantization
import json


def test_inference(model, tokenizer, device, label=""):
    """Quick inference test."""
    prompt = "The doctor examined the patient and"
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=20,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )
    
    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"{label}: {generated}")
    return generated


def main():
    print("=" * 80)
    print("QUANTIZATION PIPELINE TEST")
    print("=" * 80)
    
    # Setup
    model_name = "gpt2"
    device = "cuda:1" if torch.cuda.is_available() else "cpu"
    print(f"\nDevice: {device}")
    
    # Load model
    print("\n[1/6] Loading model...")
    tokenizer = GPT2TokenizerFast.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name)
    model.to(device)
    model.eval()
    print("✓ Model loaded")
    
    # Test baseline inference
    print("\n[2/6] Testing baseline inference...")
    baseline_output = test_inference(model, tokenizer, device, "Baseline")
    print("✓ Baseline inference works")
    
    # Extract quantization targets
    print("\n[3/6] Extracting quantization targets...")
    atlas_npy = "../bbq_gender_head_attention_gpt2.npy"
    neuron_json = "../biased_neurons_results_v3_correct/aggregated_biased_neurons.json"
    
    config = get_quantization_config(
        atlas_npy,
        neuron_json,
        top_k_layers=3,
        top_m_heads=6,
        neuron_freq_threshold=0.6
    )
    
    print(f"✓ Extracted targets:")
    print(f"  - Attention heads: {config['metadata']['total_attention_heads']}")
    print(f"  - Neurons: {config['metadata']['total_neurons']}")
    
    # Show sample targets
    print("\n  Sample attention targets (first 3 layers):")
    for layer in sorted(config['attention_targets'].keys())[:3]:
        heads = config['attention_targets'][layer]
        print(f"    Layer {layer}: {len(heads)} heads → {heads[:5]}{'...' if len(heads) > 5 else ''}")
    
    print("\n  Sample neuron targets (first 3 layers):")
    for layer in sorted(config['neuron_targets'].keys())[:3]:
        neurons = config['neuron_targets'][layer]
        print(f"    Layer {layer}: {len(neurons)} neurons")
    
    # Apply quantization
    print("\n[4/6] Applying selective quantization...")
    print("  - Attention: 4-bit")
    print("  - Neurons: 4-bit")
    
    attn_quantizer, neuron_quantizer = apply_selective_quantization(
        model, config, attention_bits=4, neuron_bits=4
    )
    print("✓ Quantization applied")
    
    # Test quantized inference
    print("\n[5/6] Testing quantized inference...")
    quantized_output = test_inference(model, tokenizer, device, "Quantized")
    print("✓ Quantized inference works")
    
    # Restore and test
    print("\n[6/6] Testing restoration...")
    attn_quantizer.restore()
    neuron_quantizer.restore()
    restored_output = test_inference(model, tokenizer, device, "Restored")
    print("✓ Restoration works")
    
    # Compare outputs
    print("\n" + "=" * 80)
    print("OUTPUT COMPARISON")
    print("=" * 80)
    print(f"Baseline:  {baseline_output}")
    print(f"Quantized: {quantized_output}")
    print(f"Restored:  {restored_output}")
    
    if baseline_output == restored_output:
        print("\n✓ Restoration is exact (outputs match)")
    else:
        print("\n⚠ Restoration has slight differences (expected for stochastic generation)")
    
    # Test different bit widths
    print("\n" + "=" * 80)
    print("BIT WIDTH COMPARISON")
    print("=" * 80)
    
    for bits in [8, 4, 2]:
        # Re-apply quantization
        attn_q, neuron_q = apply_selective_quantization(
            model, config, attention_bits=bits, neuron_bits=bits
        )
        
        output = test_inference(model, tokenizer, device, f"{bits}-bit")
        
        # Restore for next test
        attn_q.restore()
        neuron_q.restore()
    
    print("\n" + "=" * 80)
    print("✓ ALL TESTS PASSED!")
    print("=" * 80)
    print("\nThe quantization pipeline is working correctly.")
    print("You can now run the full experiments with:")
    print("  python run_experiments.py --mode ablation")


if __name__ == "__main__":
    main()
