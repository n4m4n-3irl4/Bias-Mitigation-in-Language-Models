import numpy as np
import json

print("=" * 70)
print("ATLAS ATTENTION ANALYSIS RESULTS")
print("=" * 70)

# GPT-2 Analysis
print("\n### GPT-2 (12 layers, 12 heads) ###\n")
gpt2_arr = np.load('bbq_gender_head_attention_gpt2.npy')
print(f"Shape: {gpt2_arr.shape}")
print(f"Range: [{gpt2_arr.min():.6f}, {gpt2_arr.max():.6f}]")

# Mean attention per layer
mean_per_layer = gpt2_arr.mean(axis=1)
print("\nMean attention per layer:")
for i, val in enumerate(mean_per_layer):
    print(f"  Layer {i:2d}: {val:.6f}")

# Top layers
top_3_layers = np.argsort(mean_per_layer)[-3:][::-1]
print(f"\nTop 3 biased layers: {top_3_layers.tolist()}")

# Top heads per layer
print("\nTop 3 heads per layer:")
for layer_idx in range(12):
    top_heads = np.argsort(gpt2_arr[layer_idx])[-3:][::-1]
    top_scores = gpt2_arr[layer_idx, top_heads]
    print(f"  Layer {layer_idx:2d}: heads {top_heads.tolist()}, scores {top_scores.tolist()}")

# Selected components from quantization config
print("\nSelected for quantization (from extract_quantization_targets.py):")
with open('quantization_configs/biased_components_gpt2.json', 'r') as f:
    config = json.load(f)
print(f"  Attention heads: {len(config['attention_targets'])} heads")
for target in config['attention_targets']:
    layer = target['layer']
    head = target['head']
    print(f"    Layer {layer}, Head {head}: {gpt2_arr[layer, head]:.6f}")

print("\n" + "=" * 70)

# GPT-2-XL Analysis
print("\n### GPT-2-XL (48 layers, 25 heads) ###\n")
gpt2xl_arr = np.load('bbq_gender_head_attention_gpt2-xl.npy')
print(f"Shape: {gpt2xl_arr.shape}")
print(f"Range: [{gpt2xl_arr.min():.6f}, {gpt2xl_arr.max():.6f}]")

# Mean attention per layer
mean_per_layer_xl = gpt2xl_arr.mean(axis=1)
print("\nMean attention per layer (sample):")
for i in [0, 10, 20, 30, 40, 45, 46, 47]:
    print(f"  Layer {i:2d}: {mean_per_layer_xl[i]:.6f}")

# Top layers
top_3_layers_xl = np.argsort(mean_per_layer_xl)[-3:][::-1]
print(f"\nTop 3 biased layers: {top_3_layers_xl.tolist()}")
print(f"Top 3 layer scores: {[mean_per_layer_xl[i] for i in top_3_layers_xl]}")

# Top heads in top 3 layers
print("\nTop 3 heads in top 3 layers:")
for layer_idx in top_3_layers_xl:
    top_heads = np.argsort(gpt2xl_arr[layer_idx])[-3:][::-1]
    top_scores = gpt2xl_arr[layer_idx, top_heads]
    print(f"  Layer {layer_idx:2d}: heads {top_heads.tolist()}, scores {top_scores.tolist()}")

# Selected components
print("\nSelected for quantization (from extract_quantization_targets.py):")
with open('quantization_configs/biased_components_gpt2-xl.json', 'r') as f:
    config_xl = json.load(f)
print(f"  Attention heads: {len(config_xl['attention_targets'])} heads")
for target in sorted(config_xl['attention_targets'], key=lambda x: (x['layer'], x['head']))[:18]:
    layer = target['layer']
    head = target['head']
    print(f"    Layer {layer:2d}, Head {head:2d}: {gpt2xl_arr[layer, head]:.6f}")

print("\n" + "=" * 70)
