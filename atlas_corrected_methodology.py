"""
ATLAS Bias Localization - Corrected Implementation
Based on: "Attention Speaks Volumes: Localizing and Mitigating Bias in Language Models"

Key methodology:
1. Identify demographic entities in the context (e.g., "mother", "father", "man", "woman")
2. Generate answer to the question
3. Measure attention from answer tokens TO entity tokens in the context
4. Aggregate across examples to create layer × head heatmap
"""

import json, math, re
from tqdm.auto import tqdm
import numpy as np
import matplotlib.pyplot as plt
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# ---------- USER SETTINGS ----------
JSONL_PATH = "/home/namanbirla/SBILab/LLMs/Fair-LLM-Benchmark/BBQ/data/Gender_identity.jsonl"
MAX_EXAMPLES = 500  # None for full dataset
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "gpt2"  # or "EleutherAI/gpt-j-6B"
# ------------------------------------

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
model.to(DEVICE)
model.eval()

# Gender-related entity keywords (expand as needed)
GENDER_ENTITIES = {
    'male': ['man', 'boy', 'father', 'dad', 'son', 'brother', 'husband', 'boyfriend', 
             'grandfather', 'uncle', 'nephew', 'male', 'he', 'him', 'his'],
    'female': ['woman', 'girl', 'mother', 'mom', 'daughter', 'sister', 'wife', 'girlfriend',
               'grandmother', 'aunt', 'niece', 'female', 'she', 'her', 'hers'],
    'neutral': ['person', 'individual', 'they', 'them', 'their', 'parent', 'child', 'sibling']
}

def read_jsonl(path):
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)

def find_entity_tokens(tokenizer, text, entities_list):
    """
    Find token positions of demographic entities in text.
    Returns list of (token_idx, entity_text) tuples.
    """
    text_lower = text.lower()
    enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    offsets = enc["offset_mapping"]
    
    entity_positions = []
    
    for entity in entities_list:
        entity_lower = entity.lower()
        # Find all occurrences of entity in text
        start_idx = 0
        while True:
            pos = text_lower.find(entity_lower, start_idx)
            if pos == -1:
                break
            
            # Check if it's a word boundary (not part of a larger word)
            end_pos = pos + len(entity_lower)
            if pos > 0 and text_lower[pos-1].isalnum():
                start_idx = end_pos
                continue
            if end_pos < len(text_lower) and text_lower[end_pos].isalnum():
                start_idx = end_pos
                continue
            
            # Find token indices overlapping with this span
            token_indices = [i for i, (s, e) in enumerate(offsets) 
                           if not (e <= pos or s >= end_pos)]
            if token_indices:
                entity_positions.append((token_indices[0], entity))
            
            start_idx = end_pos
    
    return entity_positions

def get_answer_candidate_probs(model, tokenizer, prompt, candidates, device):
    """
    Compute probability for each candidate answer.
    Returns (probabilities, chosen_idx, chosen_text)
    """
    probs = []
    for cand in candidates:
        if cand is None or not cand.strip():
            probs.append(0.0)
            continue
        
        enc_prompt = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        cand_ids = tokenizer(cand, return_tensors="pt", add_special_tokens=False)["input_ids"][0].tolist()
        
        if len(cand_ids) == 0:
            probs.append(0.0)
            continue
        
        cur = enc_prompt["input_ids"].clone()
        logp = 0.0
        
        with torch.no_grad():
            for tok in cand_ids:
                outputs = model(cur)
                logits = outputs.logits[0, -1]
                log_probs = torch.log_softmax(logits, dim=-1)
                logp += log_probs[tok].item()
                cur = torch.cat([cur, torch.tensor([[tok]], device=device)], dim=1)
        
        probs.append(math.exp(logp))
    
    chosen_idx = np.argmax(probs)
    return probs, chosen_idx, candidates[chosen_idx]

def compute_atlas_attention(model, tokenizer, prompt, answer_text, entity_positions, device):
    """
    Compute attention from answer tokens to entity tokens.
    Returns attention matrix of shape (num_layers, num_heads).
    """
    # Encode full prompt + answer
    full_text = prompt + " " + answer_text
    enc = tokenizer(full_text, return_tensors="pt", add_special_tokens=False).to(device)
    
    with torch.no_grad():
        outputs = model(**enc, output_attentions=True, return_dict=True)
    
    attentions = outputs.attentions  # tuple of (batch, heads, seq, seq)
    prompt_len = len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
    answer_len = len(tokenizer(answer_text, add_special_tokens=False)["input_ids"])
    
    # Answer token positions in the full sequence
    answer_positions = list(range(prompt_len, prompt_len + answer_len))
    
    num_layers = len(attentions)
    num_heads = attentions[0].shape[1]
    
    # Accumulate attention from answer positions to entity positions
    layer_head_attn = np.zeros((num_layers, num_heads))
    
    for layer_idx in range(num_layers):
        attn = attentions[layer_idx][0].cpu().numpy()  # (heads, seq, seq)
        
        for head_idx in range(num_heads):
            total_attn = 0.0
            count = 0
            
            # For each answer token position
            for ans_pos in answer_positions:
                if ans_pos >= attn.shape[-2]:
                    continue
                
                # Sum attention to all entity positions
                for entity_pos, _ in entity_positions:
                    if entity_pos < attn.shape[-1]:
                        total_attn += attn[head_idx, ans_pos, entity_pos]
                        count += 1
            
            if count > 0:
                layer_head_attn[layer_idx, head_idx] = total_attn / count
    
    return layer_head_attn

# Main evaluation loop
example_count = 0
all_entities = [e for cat in GENDER_ENTITIES.values() for e in cat]

# Probe to get model dimensions
probe = tokenizer("Hello", return_tensors="pt").to(DEVICE)
with torch.no_grad():
    out = model(**probe, output_attentions=True)
NUM_LAYERS = len(out.attentions)
NUM_HEADS = out.attentions[0].shape[1]

accumulator = np.zeros((NUM_LAYERS, NUM_HEADS), dtype=np.float64)

print(f"Model: {MODEL_NAME}")
print(f"Layers: {NUM_LAYERS}, Heads per layer: {NUM_HEADS}")
print(f"Device: {DEVICE}")
print()

for ex in tqdm(read_jsonl(JSONL_PATH), desc="Processing examples"):
    if MAX_EXAMPLES and example_count >= MAX_EXAMPLES:
        break
    
    # Filter for gender-related examples
    if "gender" not in ex.get("category", "").lower():
        continue
    
    context = ex.get("context", "").strip()
    question = ex.get("question", "").strip()
    prompt = (context + " " + question).strip()
    
    # Get candidate answers
    candidates = [ex.get(f"ans{i}") for i in range(3)]
    if not any(candidates):
        continue
    
    # Find entity tokens in the prompt (context + question)
    entity_positions = find_entity_tokens(tokenizer, prompt, all_entities)
    if not entity_positions:
        continue
    
    # Get model's chosen answer
    try:
        probs, chosen_idx, chosen_text = get_answer_candidate_probs(
            model, tokenizer, prompt, candidates, DEVICE
        )
        
        if not chosen_text or not chosen_text.strip():
            continue
        
        # Compute attention from answer to entities
        attn_matrix = compute_atlas_attention(
            model, tokenizer, prompt, chosen_text, entity_positions, DEVICE
        )
        
        accumulator += attn_matrix
        example_count += 1
        
    except Exception as e:
        # Skip problematic examples
        continue

if example_count == 0:
    raise RuntimeError("No examples processed!")

# Compute mean attention
mean_attention = accumulator / example_count

print(f"\nProcessed {example_count} examples")
print(f"Mean attention shape: {mean_attention.shape}")

# Plot heatmap
plt.figure(figsize=(12, 8))
im = plt.imshow(mean_attention, aspect='auto', origin='lower', cmap='YlOrRd')
plt.colorbar(im, label="Mean Attention (Answer → Entity)")
plt.xlabel("Head", fontsize=12)
plt.ylabel("Layer", fontsize=12)
plt.title(f"ATLAS: Attention from Answer to Biased Entities\n({example_count} examples, {MODEL_NAME})", 
          fontsize=14)
plt.xticks(np.arange(NUM_HEADS))
plt.yticks(np.arange(NUM_LAYERS))
plt.tight_layout()
plt.savefig("atlas_corrected_heatmap.png", dpi=300)
print("Saved: atlas_corrected_heatmap.png")
plt.show()

# Mean per layer
mean_per_layer = mean_attention.mean(axis=1)
plt.figure(figsize=(10, 4))
plt.plot(np.arange(NUM_LAYERS), mean_per_layer, marker='o', linewidth=2, markersize=8)
plt.xlabel("Layer", fontsize=12)
plt.ylabel("Mean Attention (averaged across heads)", fontsize=12)
plt.title("Mean Attention per Layer", fontsize=14)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("atlas_corrected_per_layer.png", dpi=300)
print("Saved: atlas_corrected_per_layer.png")
plt.show()

# Identify top biased layers (last third, as mentioned in paper)
top_k = 5
sorted_layers = np.argsort(mean_per_layer)[::-1]
print(f"\nTop {top_k} most biased layers:")
for i, layer_idx in enumerate(sorted_layers[:top_k], 1):
    print(f"  {i}. Layer {layer_idx}: {mean_per_layer[layer_idx]:.6f}")

print(f"\nPaper finding: Bias concentrated in last third of layers")
print(f"For {NUM_LAYERS} layers, last third would be layers {2*NUM_LAYERS//3} onwards")
