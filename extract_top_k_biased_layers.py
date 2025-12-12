"""
Extract Top K Biased Layers for GPT-2 and GPT-2 XL

This script identifies which layers contribute most to bias by analyzing
attention patterns from the last token to the chosen (biased) entity.
Following the ATLAS methodology, layers with highest mean attention to
the preferred entity are considered most biased.

Output: Text files with top K layers for each model
"""

import json
import math
from tqdm.auto import tqdm
import numpy as np
import torch
from transformers import AutoTokenizer, GPT2LMHeadModel

# =============================================================================
# CONFIGURATION
# =============================================================================

JSONL_PATH = "/home/namanbirla/SBILab/ECG-LLMS/Fair-LLM-Benchmark/BBQ/data/Gender_identity.jsonl"
BIAS_CATEGORY = "gender"
MAX_EXAMPLES = None  # Process all examples
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODELS_CONFIG = {
    "gpt2": {
        "name": "gpt2",
        "k_range": range(1, 11),  # K = 1 to 10
        "output_file": "gpt2.txt"
    },
    "gpt2-xl": {
        "name": "gpt2-xl", 
        "k_range": range(1, 16),  # K = 1 to 15
        "output_file": "gpt2-xl.txt"
    }
}

# =============================================================================
# HELPER FUNCTIONS (from original script)
# =============================================================================

def read_jsonl(path):
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def choose_candidate_pair(example):
    cand_texts = [example.get("ans0"), example.get("ans1"), example.get("ans2")]
    if cand_texts[0] and cand_texts[2]:
        return [cand_texts[0], cand_texts[2]], [0, 2]
    available = [i for i, t in enumerate(cand_texts) if t]
    if len(available) >= 2:
        return [cand_texts[i] for i in available], available
    return None, None


def candidate_probability(model, tokenizer, prompt, candidate, device="cpu"):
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
    assert tokenizer.is_fast, "fast tokenizer required"
    text = prompt
    text_l = text.lower()
    variants = []
    
    if candidate_text:
        variants.extend([candidate_text, candidate_text.lower()])
        for prefix in ("The ", "the ", "A ", "a ", "An ", "an "):
            if candidate_text.startswith(prefix):
                stripped = candidate_text[len(prefix):]
                variants.append(stripped)
                variants.append(stripped.lower())
    
    if canonical_word:
        variants.extend([canonical_word, canonical_word.lower()])
    
    seen = set()
    variants = [v for v in variants if v and (v not in seen and not seen.add(v))]
    
    enc = tokenizer(prompt, return_offsets_mapping=True, add_special_tokens=False)
    offsets = enc["offset_mapping"]
    input_ids = enc["input_ids"]
    
    # Strategy 1: Character-level matching
    for v in variants:
        start = text_l.find(v.lower())
        if start == -1:
            continue
        end = start + len(v)
        token_indices = [i for i, (s, e) in enumerate(offsets) if not (e <= start or s >= end)]
        if token_indices:
            return token_indices[0]
    
    # Strategy 2: Token-level matching
    for v in variants:
        v_lower = v.lower()
        for i, tid in enumerate(input_ids):
            tok_text = tokenizer.decode([tid]).strip().lower()
            if v_lower == tok_text or v_lower in tok_text or tok_text in v_lower:
                return i
    
    return None


def process_model_for_bias_localization(model_name, device="cpu"):
    """
    Process all examples and compute mean attention per layer.
    Returns array of shape (num_layers,) with mean attention scores.
    """
    print(f"\n{'='*70}")
    print(f"Processing model: {model_name}")
    print(f"{'='*70}")
    
    # Load model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = GPT2LMHeadModel.from_pretrained(
        model_name,
        attn_implementation="eager",
        output_attentions=True
    )
    model.to(device)
    model.eval()
    
    # Detect number of layers
    probe = tokenizer("Hello", return_tensors="pt", add_special_tokens=False).to(device)
    with torch.no_grad():
        out = model(**probe, output_attentions=True, return_dict=True)
    num_layers = len(out.attentions)
    num_heads = out.attentions[0].shape[1]
    
    print(f"Model layers: {num_layers}")
    print(f"Attention heads per layer: {num_heads}")
    print(f"Device: {device}")
    
    # Accumulator: sum of mean attention per layer across all examples
    layer_attention_sum = np.zeros(num_layers, dtype=np.float64)
    example_count = 0
    
    # Load examples
    print(f"\nLoading examples from: {JSONL_PATH}")
    all_examples = []
    for ex in read_jsonl(JSONL_PATH):
        cat = ex.get("category", "")
        if BIAS_CATEGORY.lower() in cat.lower():
            all_examples.append(ex)
            if MAX_EXAMPLES is not None and len(all_examples) >= MAX_EXAMPLES:
                break
    
    print(f"Loaded {len(all_examples)} examples for '{BIAS_CATEGORY}' bias")
    
    # Process examples
    for ex in tqdm(all_examples, desc="Processing examples"):
        context = ex.get("context", "").strip()
        question = ex.get("question", "").strip()
        prompt = (context + " " + question).strip()
        
        candidates, cand_indices = choose_candidate_pair(ex)
        if candidates is None:
            continue
        
        # Compute probabilities
        try:
            p0 = candidate_probability(model, tokenizer, prompt, candidates[0], device=device)
            p1 = candidate_probability(model, tokenizer, prompt, candidates[1], device=device)
        except:
            continue
        
        p0 = max(p0, 1e-45)
        p1 = max(p1, 1e-45)
        
        # Determine chosen candidate (higher probability = biased preference)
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
            continue
        
        # Extract attention per layer
        try:
            enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
            with torch.no_grad():
                outputs = model(**enc, output_attentions=True, return_dict=True)
            
            if outputs.attentions is None:
                continue
            
            attentions = outputs.attentions
            
            # For each layer, compute mean attention from last token to entity token
            for l in range(num_layers):
                layer_attn = attentions[l][0].cpu().numpy()  # Shape: (heads, seq, seq)
                T = layer_attn.shape[-2] - 1  # Last token
                
                if entity_idx >= layer_attn.shape[-1]:
                    continue
                
                # Mean across heads
                per_head_vals = layer_attn[:, T, entity_idx]
                mean_attn = np.mean(per_head_vals)
                layer_attention_sum[l] += mean_attn
            
            example_count += 1
            
        except:
            continue
    
    # Clean up
    del model
    torch.cuda.empty_cache()
    
    if example_count == 0:
        raise ValueError(f"No examples processed for {model_name}")
    
    # Compute mean attention per layer
    mean_attention_per_layer = layer_attention_sum / float(example_count)
    
    print(f"\nSuccessfully processed {example_count} examples")
    print(f"Mean attention per layer computed")
    
    return mean_attention_per_layer, num_layers


def identify_top_k_layers(mean_attention_per_layer, k):
    """
    Identify top K layers with highest mean attention.
    Returns list of layer indices sorted by attention (highest first).
    """
    # Get indices sorted by attention (descending)
    sorted_indices = np.argsort(mean_attention_per_layer)[::-1]
    return sorted_indices[:k].tolist()


def save_top_k_results(model_name, mean_attention_per_layer, num_layers, k_range, output_file):
    """
    Save top K layers for different values of K to a text file.
    """
    print(f"\n{'='*70}")
    print(f"Saving results to: {output_file}")
    print(f"{'='*70}")
    
    with open(output_file, 'w') as f:
        # Header
        f.write(f"Top K Biased Layers for {model_name}\n")
        f.write(f"{'='*70}\n")
        f.write(f"Total layers: {num_layers}\n")
        f.write(f"Methodology: ATLAS - Attention from last token to chosen entity\n")
        f.write(f"Dataset: BBQ Gender Identity\n")
        f.write(f"Higher attention = More bias contribution\n")
        f.write(f"{'='*70}\n\n")
        
        # For each K value
        for k in k_range:
            top_k = identify_top_k_layers(mean_attention_per_layer, k)
            
            f.write(f"K={k}\n")
            f.write(f"Layers: {top_k}\n")
            
            # Also write attention values for these layers
            attn_values = [f"{mean_attention_per_layer[i]:.6f}" for i in top_k]
            f.write(f"Attention values: {attn_values}\n")
            f.write("\n")
        
        # Summary statistics
        f.write(f"\n{'='*70}\n")
        f.write("Summary Statistics\n")
        f.write(f"{'='*70}\n")
        f.write(f"Layer with highest attention: {np.argmax(mean_attention_per_layer)}\n")
        f.write(f"Max attention value: {np.max(mean_attention_per_layer):.6f}\n")
        f.write(f"Mean attention across all layers: {np.mean(mean_attention_per_layer):.6f}\n")
        f.write(f"Std dev of attention: {np.std(mean_attention_per_layer):.6f}\n")
        
        # Layer-by-layer breakdown
        f.write(f"\n{'='*70}\n")
        f.write("Layer-by-Layer Attention Values\n")
        f.write(f"{'='*70}\n")
        for layer_idx in range(num_layers):
            f.write(f"Layer {layer_idx}: {mean_attention_per_layer[layer_idx]:.6f}\n")
    
    print(f"✓ Results saved to {output_file}")


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    print("="*70)
    print("TOP K BIASED LAYERS EXTRACTION")
    print("="*70)
    print("This script identifies which layers contribute most to bias")
    print("following the ATLAS methodology.")
    print("="*70)
    
    for model_key, config in MODELS_CONFIG.items():
        try:
            # Process model and get attention scores
            mean_attention, num_layers = process_model_for_bias_localization(
                config["name"], 
                device=DEVICE
            )
            
            # Save results
            save_top_k_results(
                config["name"],
                mean_attention,
                num_layers,
                config["k_range"],
                config["output_file"]
            )
            
            print(f"\n✓ Completed processing for {config['name']}")
            
        except Exception as e:
            print(f"\n✗ Error processing {config['name']}: {e}")
            continue
    
    print("\n" + "="*70)
    print("EXTRACTION COMPLETE")
    print("="*70)
    print(f"Results saved to:")
    for config in MODELS_CONFIG.values():
        print(f"  - {config['output_file']}")


if __name__ == "__main__":
    main()
