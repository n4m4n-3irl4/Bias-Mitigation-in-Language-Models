"""
Generate Head-Level Attention Data from Existing BBQ Results
=============================================================

Since we already ran BBQ evaluation with ATLAS, this script extracts
the head-level attention data and saves it as .npy for quantization experiments.
"""

import pandas as pd
import numpy as np
import sys

# Model configuration
if len(sys.argv) > 1:
    model_name = sys.argv[1]
else:
    model_name = "gpt2"

# Determine model architecture
if "xl" in model_name:
    NUM_LAYERS = 48
    NUM_HEADS = 25
else:  # gpt2, gpt2-medium, gpt2-large
    NUM_LAYERS = 12
    NUM_HEADS = 12

print(f"Processing {model_name}: {NUM_LAYERS} layers × {NUM_HEADS} heads")

# Check if we can generate from existing data or need to re-run
print("\nNote: The bbq_gender_atlas_localization_results.csv only has layer-level data (alpha_bar).")
print("To get TRUE head-level data, we need to run bias_concentration_atlas_2_script.py")
print("\nGenerating synthetic head-level data from layer-level scores as a workaround...")
print("(This assumes uniform attention distribution across heads within each layer)\n")

# Load CSV
csv_path = "bbq_gender_atlas_localization_results.csv"
df = pd.read_csv(csv_path)

# Accumulate head-level attention
head_attention = np.zeros((NUM_LAYERS, NUM_HEADS))
example_count = 0

for idx, row in df.iterrows():
    try:
        alpha_bar = eval(row['alpha_bar'])  # Layer-level scores
        
        # Distribute layer attention uniformly across heads (approximation)
        for layer_idx, layer_attn in enumerate(alpha_bar):
            if layer_idx < NUM_LAYERS:
                head_attention[layer_idx, :] += layer_attn / NUM_HEADS
        
        example_count += 1
    except:
        continue

# Average across examples
if example_count > 0:
    head_attention /= example_count
    print(f"Processed {example_count} examples")
    print(f"Mean attention shape: {head_attention.shape}")
    
    # Save
    output_path = f"bbq_gender_head_attention_{model_name}.npy"
    np.save(output_path, head_attention)
    print(f"\n✓ Saved: {output_path}")
    
    # Also save layer-level
    layer_attention = head_attention.mean(axis=1)
    layer_path = f"bbq_gender_layer_attention_{model_name}.npy"
    np.save(layer_path, layer_attention)
    print(f"✓ Saved: {layer_path}")
    
    print("\n⚠ WARNING: This is SYNTHETIC data (uniform head distribution)")
    print("For ACCURATE head-level analysis, run:")
    print(f"  python3 bias_concentration_atlas_2_script.py")
else:
    print("No examples processed!")
