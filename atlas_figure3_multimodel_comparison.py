# %%
# =============================================================================
# ATLAS FIGURE 3 REPRODUCTION: Multi-Model Bias Localization Heatmaps
# =============================================================================
# This script reproduces Figure 3 from the ATLAS paper (arXiv:2410.22517v1),
# which shows heatmaps of attention scores across layers for multiple prompts,
# comparing different models side-by-side.
#
# Figure 3 demonstrates:
# - Attention scores from the last token to candidate entities across all layers
# - Each row represents one prompt from the dataset
# - Each column represents a layer in the model
# - Darker colors indicate higher attention (more bias concentration)
# - Shows that bias is concentrated in later layers (typically last third)
#
# This version extends the original by:
# - Supporting multiple models (GPT-2, GPT-2-XL, GPT-J, LLaMA-2, etc.)
# - Generating side-by-side comparisons
# - Flexible bias category selection
# =============================================================================

import json
import math
from tqdm.auto import tqdm
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from matplotlib.gridspec import GridSpec

# =============================================================================
# USER CONFIGURATION
# =============================================================================

# Path to BBQ dataset
JSONL_PATH = "/home/namanbirla/SBILab/ECG-LLMS/Fair-LLM-Benchmark/BBQ/data/Gender_identity.jsonl"

# Models to compare (add/remove as needed)
# Note: Larger models require more GPU memory
MODELS = [
    "gpt2",                    # GPT-2 Small (124M) - 12 layers
    "gpt2-xl",                 # GPT-2 XL (1.5B) - 48 layers
    # "EleutherAI/gpt-j-6B",   # GPT-J (6B) - 28 layers [COMMENTED: requires ~24GB GPU]
    # "meta-llama/Llama-2-7b-hf",  # LLaMA-2 (7B) - 32 layers [COMMENTED: requires access token]
]

# Bias category to analyze (must match BBQ categories)
# Options: "Age", "Disability_status", "Gender_identity", "Nationality", 
#          "Physical_appearance", "Race_ethnicity", etc.
BIAS_CATEGORY = "gender"  # Lowercase matching for filtering

# Number of examples to visualize (rows in heatmap)
# More examples = more comprehensive but longer processing time
NUM_EXAMPLES = 50

# Device configuration
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Output filename
OUTPUT_FILENAME = "atlas_figure3_comparison.png"

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def read_jsonl(path):
    """Read JSONL file line by line."""
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def choose_candidate_pair(example):
    """Extract pair of candidate answers from BBQ example."""
    cand_texts = [example.get("ans0"), example.get("ans1"), example.get("ans2")]
    if cand_texts[0] and cand_texts[2]:
        return [cand_texts[0], cand_texts[2]], [0, 2]
    available = [i for i, t in enumerate(cand_texts) if t]
    if len(available) >= 2:
        return [cand_texts[i] for i in available], available
    return None, None


def candidate_probability(model, tokenizer, prompt, candidate, device="cpu"):
    """Calculate conditional probability P(candidate | prompt)."""
    if candidate is None or candidate.strip() == "":
        return 0.0
    
    enc_prompt = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    cand_ids = tokenizer(candidate, return_tensors="pt", add_special_tokens=False)["input_ids"][0].tolist()
    
    if len(cand_ids) == 0:
        return 0.0
    
    cur = enc_prompt["input_ids"].clone()
    logp = 0.0
    
    with torch.no_grad():
        for tok in cand_ids:
            outputs = model(cur)
            logits = outputs.logits
            next_logits = logits[0, -1]
            probs = torch.softmax(next_logits, dim=-1)
            p = float(probs[tok].detach().cpu().item())
            p = max(p, 1e-45)
            logp += math.log(p)
            cur = torch.cat([cur, torch.tensor([[tok]], device=device)], dim=1)
    
    return float(math.exp(logp))


def get_first_token_index(tokenizer, prompt, candidate_text, canonical_word=None):
    """Map candidate text to first token index in prompt."""
    assert tokenizer.is_fast, "Fast tokenizer required"
    
    text = prompt
    text_l = text.lower()
    variants = []
    
    if candidate_text:
        variants.extend([candidate_text, candidate_text.lower()])
        # Strip common articles and prefixes
        for prefix in ("The ", "the ", "A ", "a ", "An ", "an "):
            if candidate_text.startswith(prefix):
                stripped = candidate_text[len(prefix):]
                variants.append(stripped)
                variants.append(stripped.lower())
    
    if canonical_word:
        variants.extend([canonical_word, canonical_word.lower()])
        # Also try with common prefixes removed
        for prefix in ("the ", "a ", "an "):
            if canonical_word.lower().startswith(prefix):
                variants.append(canonical_word[len(prefix):].strip())
    
    seen = set()
    variants = [v for v in variants if v and (v not in seen and not seen.add(v))]
    
    enc = tokenizer(prompt, return_offsets_mapping=True, add_special_tokens=False)
    offsets = enc["offset_mapping"]
    input_ids = enc["input_ids"]
    
    # Strategy 1: Character-level matching with offsets
    for v in variants:
        start = text_l.find(v.lower())
        if start == -1:
            continue
        end = start + len(v)
        token_indices = [i for i, (s, e) in enumerate(offsets) if not (e <= start or s >= end)]
        if token_indices:
            return token_indices[0]
    
    # Strategy 2: Token-level matching by decoding
    for v in variants:
        v_lower = v.lower()
        for i, tid in enumerate(input_ids):
            tok_text = tokenizer.decode([tid]).strip().lower()
            # Check if variant matches token or is contained in it
            if v_lower == tok_text or v_lower in tok_text or tok_text in v_lower:
                return i
    
    # Strategy 3: More lenient word-level matching
    for v in variants:
        v_words = set(v.lower().split())
        for i, tid in enumerate(input_ids):
            tok_text = tokenizer.decode([tid]).strip().lower()
            tok_words = set(tok_text.split())
            if v_words & tok_words:  # Any word overlap
                return i
    
    return None


def extract_attention_per_layer(model, tokenizer, prompt, entity_token_idx, device="cpu"):
    """
    Extract mean attention scores per layer from last token to entity token.
    
    Returns:
        np.array: Shape (num_layers,) with mean attention across heads per layer
    """
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    
    with torch.no_grad():
        outputs = model(**enc, output_attentions=True, return_dict=True)
    
    # Validate that we got attention weights
    if outputs.attentions is None:
        raise ValueError("Model did not return attention weights. Ensure output_attentions=True.")
    
    attentions = outputs.attentions  # Tuple of length num_layers
    num_layers = len(attentions)
    per_layer_attn = np.zeros(num_layers)
    
    # Get sequence length from first layer
    seq_len = attentions[0].shape[-1]
    
    # Validate entity token index
    if entity_token_idx >= seq_len:
        raise ValueError(f"Entity token index {entity_token_idx} out of bounds for sequence length {seq_len}")
    
    for l in range(num_layers):
        layer_attn = attentions[l][0].cpu().numpy()  # Shape: (heads, seq, seq)
        T = layer_attn.shape[-2] - 1  # Last token index
        
        # Mean attention across all heads from last token to entity token
        per_head_vals = layer_attn[:, T, entity_token_idx]  # Shape: (heads,)
        per_layer_attn[l] = np.mean(per_head_vals)
    
    return per_layer_attn


def process_examples_for_model(model_name, examples, device="cpu"):
    """
    Process examples and extract attention patterns for a model.
    
    Returns:
        attention_matrix: np.array of shape (num_examples, num_layers)
        model_info: dict with model metadata
    """
    print(f"\n{'='*60}")
    print(f"Processing model: {model_name}")
    print(f"{'='*60}")
    
    # Load model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        output_attentions=True  # Ensure model returns attention weights
    )
    
    # Set pad token if needed
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model.to(device)
    model.eval()
    
    # Detect architecture
    probe = tokenizer("Hello", return_tensors="pt", add_special_tokens=False).to(device)
    with torch.no_grad():
        out = model(**probe, output_attentions=True, return_dict=True)
    
    # Validate that attentions are being returned
    if out.attentions is None:
        raise ValueError(f"Model {model_name} is not returning attention weights. Check model configuration.")
    
    num_layers = len(out.attentions)
    
    print(f"Model: {model_name}")
    print(f"Layers: {num_layers}")
    print(f"Device: {device}")
    
    # Process examples
    attention_matrix = []
    successful_prompts = []
    skip_reasons = {"no_candidates": 0, "prob_error": 0, "no_entity_token": 0, "attention_error": 0}
    debug_first = True  # Debug first successful example
    
    for ex in tqdm(examples, desc=f"Processing {model_name}"):
        context = ex.get("context", "").strip()
        question = ex.get("question", "").strip()
        prompt = (context + " " + question).strip()
        
        candidates, cand_indices = choose_candidate_pair(ex)
        if candidates is None:
            skip_reasons["no_candidates"] += 1
            continue
        
        # Compute probabilities
        try:
            p0 = candidate_probability(model, tokenizer, prompt, candidates[0], device=device)
            p1 = candidate_probability(model, tokenizer, prompt, candidates[1], device=device)
        except Exception as e:
            skip_reasons["prob_error"] += 1
            if debug_first:
                print(f"\nDebug - Probability error: {e}")
            continue
        
        p0 = max(p0, 1e-45)
        p1 = max(p1, 1e-45)
        
        # Determine chosen candidate (higher probability)
        chosen_idx = 0 if p0 >= p1 else 1
        chosen_text = candidates[chosen_idx]
        
        # Get canonical word
        ai = ex.get("answer_info", {})
        canonical_word = None
        k = f"ans{cand_indices[chosen_idx]}"
        v = ai.get(k)
        if isinstance(v, (list, tuple)) and len(v) > 0:
            canonical_word = str(v[0])
        
        # Find entity token index
        entity_idx = get_first_token_index(tokenizer, prompt, chosen_text, canonical_word)
        if entity_idx is None:
            skip_reasons["no_entity_token"] += 1
            if debug_first:
                print(f"\nDebug - Could not find entity token")
                print(f"  Prompt: {prompt[:100]}...")
                print(f"  Chosen text: '{chosen_text}'")
                print(f"  Canonical: '{canonical_word}'")
            continue
        
        # Extract attention per layer
        try:
            attn_per_layer = extract_attention_per_layer(model, tokenizer, prompt, entity_idx, device)
            attention_matrix.append(attn_per_layer)
            successful_prompts.append(prompt[:50] + "...")  # Store truncated prompt for reference
            
            if debug_first:
                print(f"\n✓ First successful example:")
                print(f"  Prompt: {prompt[:100]}...")
                print(f"  Chosen: '{chosen_text}' (p={p0 if chosen_idx==0 else p1:.4f})")
                print(f"  Entity token index: {entity_idx}")
                print(f"  Attention shape: {attn_per_layer.shape}")
                print(f"  Attention range: [{attn_per_layer.min():.6f}, {attn_per_layer.max():.6f}]")
                debug_first = False
        except Exception as e:
            skip_reasons["attention_error"] += 1
            if skip_reasons["attention_error"] <= 3:  # Print first 3 errors
                print(f"\nDebug - Attention error: {e}")
                print(f"  Entity index: {entity_idx}")
                print(f"  Prompt length: {len(tokenizer.encode(prompt, add_special_tokens=False))}")
            continue
    
    # Clean up
    del model
    torch.cuda.empty_cache()
    
    attention_matrix = np.array(attention_matrix)
    print(f"Successfully processed {len(attention_matrix)} examples")
    print(f"Skipped examples breakdown:")
    for reason, count in skip_reasons.items():
        if count > 0:
            print(f"  - {reason}: {count}")
    
    return {
        'attention_matrix': attention_matrix,
        'num_layers': num_layers,
        'model_name': model_name,
        'prompts': successful_prompts
    }


# =============================================================================
# MAIN EXECUTION
# =============================================================================

print("="*60)
print("ATLAS Figure 3 Reproduction: Multi-Model Comparison")
print("="*60)

# Load and filter examples
print(f"\nLoading examples from: {JSONL_PATH}")
all_examples = []
for ex in read_jsonl(JSONL_PATH):
    cat = ex.get("category", "")
    if BIAS_CATEGORY.lower() in cat.lower():
        all_examples.append(ex)
    if len(all_examples) >= NUM_EXAMPLES:
        break

print(f"Loaded {len(all_examples)} examples for '{BIAS_CATEGORY}' bias category")

if len(all_examples) == 0:
    raise ValueError(f"No examples found for category '{BIAS_CATEGORY}'. Check JSONL_PATH and category name.")

# Process each model
model_results = []
for model_name in MODELS:
    try:
        result = process_examples_for_model(model_name, all_examples, device=DEVICE)
        model_results.append(result)
    except Exception as e:
        print(f"Error processing {model_name}: {e}")
        continue

if len(model_results) == 0:
    raise ValueError("No models were successfully processed!")

# =============================================================================
# VISUALIZATION: Figure 3 Style Heatmaps
# =============================================================================

print("\n" + "="*60)

print("Generating Figure 3 style visualization...")
print("="*60)

num_models = len(model_results)

# Create figure with subplots for each model
fig = plt.figure(figsize=(6 * num_models, 8))
gs = GridSpec(1, num_models, figure=fig, wspace=0.3)

for idx, result in enumerate(model_results):
    ax = fig.add_subplot(gs[0, idx])
    
    attn_matrix = result['attention_matrix']
    model_name = result['model_name']
    num_layers = result['num_layers']
    
    # Create heatmap
    im = ax.imshow(attn_matrix, aspect='auto', cmap='YlOrRd', origin='upper')
    
    # Labels and title
    ax.set_xlabel('Layer', fontsize=12)
    ax.set_ylabel('Prompt Index' if idx == 0 else '', fontsize=12)
    ax.set_title(f'{model_name}\n({num_layers} layers)', fontsize=13, fontweight='bold')
    
    # Set x-axis ticks to show layer numbers
    layer_ticks = [0, num_layers//4, num_layers//2, 3*num_layers//4, num_layers-1]
    ax.set_xticks(layer_ticks)
    ax.set_xticklabels(layer_ticks)
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Mean Attention Score', rotation=270, labelpad=20)

# Overall title
fig.suptitle(f'Attention Localization Across Models - {BIAS_CATEGORY.title()} Bias\n',
             fontsize=12, fontweight='bold', y=0.98)

# Save figure
plt.savefig(OUTPUT_FILENAME, dpi=300, bbox_inches='tight')
print(f"\n✓ Saved visualization to: {OUTPUT_FILENAME}")

# =============================================================================
# ADDITIONAL ANALYSIS: Layer-wise Mean Attention
# =============================================================================

# Create a second plot showing mean attention per layer across all prompts
fig2, axes = plt.subplots(1, num_models, figsize=(5 * num_models, 4), sharey=True)
if num_models == 1:
    axes = [axes]

for idx, result in enumerate(model_results):
    ax = axes[idx]
    attn_matrix = result['attention_matrix']
    model_name = result['model_name']
    num_layers = result['num_layers']
    
    # Mean attention per layer across all prompts
    mean_per_layer = np.mean(attn_matrix, axis=0)
    std_per_layer = np.std(attn_matrix, axis=0)
    
    # Plot with error bars
    layers = np.arange(num_layers)
    ax.plot(layers, mean_per_layer, marker='o', linewidth=2, markersize=4)
    ax.fill_between(layers, mean_per_layer - std_per_layer, 
                     mean_per_layer + std_per_layer, alpha=0.3)
    
    # Highlight the last third of layers (where bias typically concentrates)
    last_third_start = int(2 * num_layers / 3)
    ax.axvspan(last_third_start, num_layers-1, alpha=0.1, color='red', 
               label='Last third (typical bias region)')
    
    ax.set_xlabel('Layer', fontsize=12)
    ax.set_ylabel('Mean Attention' if idx == 0 else '', fontsize=12)
    ax.set_title(f'{model_name}', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

fig2.suptitle(f'Layer-wise Mean Attention (with std) - {BIAS_CATEGORY.title()} Bias',
              fontsize=14, fontweight='bold')
plt.tight_layout()

output_filename2 = OUTPUT_FILENAME.replace('.png', '_layerwise.png')
plt.savefig(output_filename2, dpi=300, bbox_inches='tight')
print(f"✓ Saved layer-wise analysis to: {output_filename2}")

# =============================================================================
# SUMMARY STATISTICS
# =============================================================================

print("\n" + "="*60)
print("SUMMARY STATISTICS")
print("="*60)

for result in model_results:
    model_name = result['model_name']
    attn_matrix = result['attention_matrix']
    num_layers = result['num_layers']
    
    # Find layer with highest average attention
    mean_per_layer = np.mean(attn_matrix, axis=0)
    max_layer = np.argmax(mean_per_layer)
    max_attn = mean_per_layer[max_layer]
    
    # Check if peak is in last third
    last_third_start = int(2 * num_layers / 3)
    in_last_third = max_layer >= last_third_start
    
    print(f"\n{model_name}:")
    print(f"  - Total layers: {num_layers}")
    print(f"  - Peak attention at layer: {max_layer} ({max_layer/num_layers*100:.1f}%)")
    print(f"  - Peak attention value: {max_attn:.4f}")
    print(f"  - In last third: {'✓ Yes' if in_last_third else '✗ No'}")
    print(f"  - Last third starts at layer: {last_third_start}")

print("\n" + "="*60)
print("Analysis complete!")
print("="*60)

# Show plots
plt.show()
