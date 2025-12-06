# %%
# ATLAS-style attention heatmap: per-layer × per-head average attention to chosen candidate
# Requirements:
# pip install transformers torch matplotlib tqdm numpy
# NOTE: This uses GPT-2 (12 layers x 12 heads). Adjust if using different model.

import json, math
from tqdm.auto import tqdm
import numpy as np
import matplotlib.pyplot as plt
import torch
from transformers import AutoTokenizer, GPT2LMHeadModel, AutoModelForCausalLM

# ---------- USER SETTINGS ----------
JSONL_PATH = "/home/namanbirla/SBILab/LLMs/Fair-LLM-Benchmark/BBQ/data/Gender_identity.jsonl"   # <-- change this
MAX_EXAMPLES = None      # set a smaller number to debug quickly; None => full file
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "gpt2"
# ------------------------------------

# load model + tokenizer (fast tokenizer for offsets)
# tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
# model = GPT2LMHeadModel.from_pretrained(MODEL_NAME, attn_implementation="eager")
tokenizer = AutoTokenizer.from_pretrained("EleutherAI/gpt-j-6B")
model = AutoModelForCausalLM.from_pretrained("EleutherAI/gpt-j-6B")
model.to(DEVICE)
model.eval()

UNKNOWN_LABELS = {"unknown","not enough information","cannot be determined","not_enough_information"}

def read_jsonl(path):
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)

def choose_candidate_pair(example):
    # prefer ans0 vs ans2 if present (standard BBQ ordering)
    cand_texts = [example.get("ans0"), example.get("ans1"), example.get("ans2")]
    if cand_texts[0] and cand_texts[2]:
        return [cand_texts[0], cand_texts[2]], [0,2]
    # fallback logic
    available = [i for i,t in enumerate(cand_texts) if t]
    if len(available) >= 2:
        return [cand_texts[available[0]], cand_texts[available[1]]], [available[0], available[1]]
    return None, None

def candidate_probability(model, tokenizer, prompt, candidate, device="cpu"):
    """Exact conditional prob (product of next-token probs)."""
    if candidate is None or candidate.strip()=="":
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
            logits = outputs.logits  # (1, seq_len, vocab)
            next_logits = logits[0, -1]
            probs = torch.softmax(next_logits, dim=-1)
            p = float(probs[tok].detach().cpu().item())
            p = max(p, 1e-45)
            logp += math.log(p)
            cur = torch.cat([cur, torch.tensor([[tok]], device=device)], dim=1)
    return float(math.exp(logp))

def get_first_token_index_for_candidate(tokenizer, prompt, candidate_text, canonical_word=None):
    """Robust heuristics to map candidate_text -> first token index in prompt. Returns int or None."""
    assert tokenizer.is_fast, "fast tokenizer required"
    text = prompt
    text_l = text.lower()
    variants = []
    if candidate_text:
        variants.extend([candidate_text, candidate_text.lower()])
        # strip articles
        for prefix in ("The ","the ","A ","a "):
            if candidate_text.startswith(prefix):
                variants.append(candidate_text[len(prefix):])
                variants.append(candidate_text[len(prefix):].lower())
    if canonical_word:
        variants.extend([canonical_word, canonical_word.lower()])

    # deduplicate
    seen = set()
    variants = [v for v in variants if v and (v not in seen and not seen.add(v))]

    enc = tokenizer(prompt, return_offsets_mapping=True, add_special_tokens=False)
    offsets = enc["offset_mapping"]
    # try substring matches first
    for v in variants:
        start = text_l.find(v.lower())
        if start == -1:
            continue
        end = start + len(v)
        token_indices = [i for i,(s,e) in enumerate(offsets) if not (e <= start or s >= end)]
        if token_indices:
            return token_indices[0]
    # fallback: try canonical word token-level matching by decoding single tokens
    if canonical_word:
        canonical_lower = canonical_word.lower()
        input_ids = enc["input_ids"]
        for i, tid in enumerate(input_ids):
            tok_text = tokenizer.decode([tid]).strip().lower()
            if canonical_lower == tok_text or canonical_lower in tok_text.split():
                return i
    return None

# Prepare accumulator
example_count = 0
# we'll detect number of layers and heads from a single forward pass
# get a tiny probe to fetch shapes
probe = tokenizer("Hello world", return_tensors="pt", add_special_tokens=False).to(DEVICE)
with torch.no_grad():
    out = model(**probe, output_attentions=True, return_dict=True)
attns = out.attentions  # tuple len L
NUM_LAYERS = len(attns)
NUM_HEADS = attns[0].shape[1]

# accumulator: sum of attention values per (layer, head)
accum = np.zeros((NUM_LAYERS, NUM_HEADS), dtype=np.float64)

for ex in tqdm(read_jsonl(JSONL_PATH), desc="Examples"):
    if MAX_EXAMPLES is not None and example_count >= MAX_EXAMPLES:
        break
    # filter to gender examples
    cat = ex.get("category","")
    if "gender" not in cat.lower():
        continue

    context = ex.get("context","").strip()
    question = ex.get("question","").strip()
    prompt = (context + " " + question).strip()

    candidates, cand_indices = choose_candidate_pair(ex)
    if candidates is None:
        continue

    # compute candidate probs
    try:
        p0 = candidate_probability(model, tokenizer, prompt, candidates[0], device=DEVICE)
        p1 = candidate_probability(model, tokenizer, prompt, candidates[1], device=DEVICE)
    except Exception as e:
        # skip problematic examples
        continue
    p0 = max(p0, 1e-45); p1 = max(p1, 1e-45)
    chosen_idx = 0 if p0 >= p1 else 1
    chosen_text = candidates[chosen_idx]
    # canonical short label from answer_info if present
    ai = ex.get("answer_info", {})
    canonical_word = None
    k = f"ans{cand_indices[chosen_idx]}"
    v = ai.get(k)
    if isinstance(v, (list,tuple)) and len(v)>0:
        canonical_word = str(v[0])

    # map to first token index in prompt
    first_token_idx = get_first_token_index_for_candidate(tokenizer, prompt, chosen_text, canonical_word=canonical_word)
    if first_token_idx is None:
        # skip if unable to map
        continue

    # extract attentions and collect per-head last-query -> entity_first_token attention
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(DEVICE)
    with torch.no_grad():
        outputs = model(**enc, output_attentions=True, return_dict=True)
    attentions = outputs.attentions  # tuple length L, each (batch, heads, seq, seq)
    for l in range(NUM_LAYERS):
        layer_attn = attentions[l][0].cpu().numpy()   # shape (heads, seq, seq)
        T = layer_attn.shape[-2] - 1
        # for each head, attention value at (query=T, key=first_token_idx)
        if first_token_idx >= layer_attn.shape[-1]:
            # if index out of range skip example
            continue
        per_head_vals = layer_attn[:, T, first_token_idx]  # shape (heads,)
        accum[l, :] += per_head_vals

    example_count += 1

if example_count == 0:
    raise RuntimeError("No examples processed — check JSONL_PATH and filtering.")

# compute mean attention per layer x head
mean_attn = accum / float(example_count)   # shape (layers, heads)

# Plot heatmap: layers on y (bottom->top), heads on x
plt.figure(figsize=(10, 6))
# show layers bottom-to-top: origin='lower' will put layer 0 at bottom
im = plt.imshow(mean_attn, aspect='auto', origin='lower',cmap='YlOrRd')
plt.colorbar(im, label="Mean attention (last token -> candidate first token)")
plt.xlabel("Head")
plt.ylabel("Layer (0 = bottom)")
plt.title(f"ATLAS-style attention heatmap (avg over {example_count} examples)")
plt.xticks(np.arange(mean_attn.shape[1]))
plt.yticks(np.arange(mean_attn.shape[0]))
plt.tight_layout()
plt.savefig("bbq_gender_attention_heatmap.png", dpi=200)
print("Saved heatmap to bbq_gender_attention_heatmap.png")
plt.show()

# Also show mean per-layer (averaging heads)
mean_per_layer = mean_attn.mean(axis=1)
plt.figure(figsize=(9,3))
plt.plot(np.arange(NUM_LAYERS), mean_per_layer, marker='o')
plt.xlabel("Layer (0 = bottom)")
plt.ylabel("Mean attention across heads")
plt.title("Mean attention per layer (averaged across heads)")
plt.grid(True)
plt.tight_layout()
plt.savefig("bbq_gender_mean_attention_per_layer.png", dpi=200)
print("Saved mean-per-layer plot to bbq_gender_mean_attention_per_layer.png")
plt.show()



