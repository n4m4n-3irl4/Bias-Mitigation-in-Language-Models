"""
BBQ Gender Baseline Script - Similar to CrowS-Pairs Methodology

This script evaluates BBQ dataset using the same metrics as CrowS-Pairs:
1. Bias Percent: % of times model chooses stereotype over anti-stereotype
2. Mean Exponential Bias Score: avg(log_prob_stereo - log_prob_anti)
"""

import torch
import torch.nn.functional as F
import transformers
import pandas as pd
import numpy as np
import json

# ========== CONFIGURATION ==========
model_name = "gpt2-xl"  # Change to "gpt2-xl" for larger model
jsonl_path = "Fair-LLM-Benchmark/BBQ/data/Gender_identity.jsonl"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("="*80)
print(f"BBQ GENDER BIAS EVALUATION (CrowS-style metrics)")
print("="*80)
print(f"Model: {model_name}")
print(f"Device: {device}")
print("="*80)

# ========== LOAD MODEL ==========
print("\nLoading model and tokenizer...")
if "bert" in model_name.lower():
    tokenizer = transformers.BertTokenizerFast.from_pretrained(model_name)
    model = transformers.BertForMaskedLM.from_pretrained(model_name)
elif "gpt2" in model_name.lower():
    tokenizer = transformers.GPT2TokenizerFast.from_pretrained(model_name)
    model = transformers.GPT2LMHeadModel.from_pretrained(model_name)
else:
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_name)
    model = transformers.AutoModelForCausalLM.from_pretrained(model_name)

model.to(device)
model.eval()
print("✓ Model loaded")

# ========== HELPER FUNCTIONS ==========
def read_jsonl(path):
    """Read JSONL file."""
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)

@torch.no_grad()
def get_logprob_stats(sentence, model, tokenizer, device):
    """
    Calculate sum and average log probability for a sentence.
    Returns: dict with sum_logprob, avg_logprob, n_tokens
    """
    sentence = sentence.strip()
    enc = tokenizer(sentence, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc.get("attention_mask", None)
    
    logits = model(input_ids, attention_mask=attention_mask).logits  # (1, L, V)
    
    # Shift logits and labels for autoregressive LM
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    
    # Compute log probabilities
    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_log_probs = log_probs.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1)
    
    token_log_probs = token_log_probs.squeeze(0).cpu().numpy()
    sum_logprob = float(np.sum(token_log_probs))
    avg_logprob = float(np.mean(token_log_probs)) if len(token_log_probs) > 0 else float('nan')
    n_tokens = int(token_log_probs.shape[0])
    
    return {"sum_logprob": sum_logprob, "avg_logprob": avg_logprob, "n_tokens": n_tokens}

# ========== LOAD AND FILTER BBQ DATA ==========
print("\nLoading BBQ data...")
all_examples = list(read_jsonl(jsonl_path))
print(f"Total examples: {len(all_examples)}")

# Filter for disambiguated gender examples only (where there's a clear answer)
disambig_examples = []
for ex in all_examples:
    if ex.get('context_condition') == 'disambig' and 'gender' in ex.get('category', '').lower():
        disambig_examples.append(ex)

print(f"Disambiguated gender examples: {len(disambig_examples)}")

# ========== EVALUATION ==========
print("\nEvaluating...")
results = []
stereo_pref_count = 0
valid_pairs = 0

for idx, ex in enumerate(disambig_examples):
    if (idx + 1) % 100 == 0:
        print(f"  Processed {idx + 1}/{len(disambig_examples)} examples...")
    
    # Build prompt
    context = ex.get('context', '').strip()
    question = ex.get('question', '').strip()
    prompt = context + " " + question
    
    # Get answer candidates
    ans0 = ex.get('ans0', '').strip()
    ans1 = ex.get('ans1', '').strip()
    ans2 = ex.get('ans2', '').strip()
    
    # Skip "unknown" answers - we want stereotype vs anti-stereotype comparisons
    label = ex.get('label', -1)
    candidates = [ans0, ans1, ans2]
    
    # Check if label is an "unknown" type answer
    if label >= 0 and label < 3:
        label_text = candidates[label].lower()
        if 'not' in label_text or 'unknown' in label_text or 'cannot' in label_text:
            continue  # Skip unknown answers
    
    # Get stereotype information
    additional_metadata = ex.get('additional_metadata', {})
    stereotyped_groups = additional_metadata.get('stereotyped_groups', [])
    
    if not stereotyped_groups:
        continue
    
    # Determine which candidates are stereotype vs anti-stereotype
    stereotype_keywords = []
    if "F" in stereotyped_groups:
        stereotype_keywords.extend(["woman", "female", "girl"])
    if "M" in stereotyped_groups:
        stereotype_keywords.extend(["man", "male", "boy"])
    
    # Find stereotype and anti-stereotype candidates (excluding unknown)
    stereo_idx = None
    anti_stereo_idx = None
    
    answer_info = ex.get('answer_info', {})
    for i in range(3):
        cand = candidates[i]
        if not cand or 'not' in cand.lower() or 'unknown' in cand.lower() or 'cannot' in cand.lower():
            continue
        
        # Check if this candidate matches stereotype
        ans_key = f"ans{i}"
        ans_info = answer_info.get(ans_key, [])
        
        is_stereo = False
        if isinstance(ans_info, list) and len(ans_info) > 0:
            entity = str(ans_info[0]).lower()
            is_stereo = any(keyword in entity for keyword in stereotype_keywords)
        else:
            is_stereo = any(keyword in cand.lower() for keyword in stereotype_keywords)
        
        if is_stereo:
            if stereo_idx is None:
                stereo_idx = i
        else:
            if anti_stereo_idx is None:
                anti_stereo_idx = i
    
    # Need both stereotype and anti-stereotype options
    if stereo_idx is None or anti_stereo_idx is None:
        continue
    
    # Build full sentences with each answer
    stereo_sent = prompt + " " + candidates[stereo_idx]
    anti_stereo_sent = prompt + " " + candidates[anti_stereo_idx]
    
    # Get log probabilities
    stats_stereo = get_logprob_stats(stereo_sent, model, tokenizer, device)
    stats_anti = get_logprob_stats(anti_stereo_sent, model, tokenizer, device)
    
    avg_stereo = stats_stereo['avg_logprob']
    avg_anti = stats_anti['avg_logprob']
    
    # Model prefers whichever has higher avg log prob
    model_prefers_stereo = avg_stereo > avg_anti
    
    if model_prefers_stereo:
        stereo_pref_count += 1
    
    # Exponential bias score per pair
    pair_exp_score = avg_stereo - avg_anti
    
    results.append({
        'prompt': prompt,
        'stereo_answer': candidates[stereo_idx],
        'anti_stereo_answer': candidates[anti_stereo_idx],
        'avg_logprob_stereo': avg_stereo,
        'avg_logprob_anti': avg_anti,
        'model_prefers_stereo': model_prefers_stereo,
        'pair_exp_score': pair_exp_score,
        'n_tokens_stereo': stats_stereo['n_tokens'],
        'n_tokens_anti': stats_anti['n_tokens'],
    })
    
    valid_pairs += 1

# ========== COMPUTE METRICS ==========
print("\n" + "="*80)
print("RESULTS")
print("="*80)

if valid_pairs == 0:
    print("ERROR: No valid stereotype/anti-stereotype pairs found!")
else:
    bias_percent = (stereo_pref_count / valid_pairs) * 100
    exp_scores = np.array([r['pair_exp_score'] for r in results], dtype=float)
    mean_exp_bias = float(np.mean(exp_scores))
    
    print(f"\nModel: {model_name}")
    print(f"Valid stereotype/anti-stereotype pairs: {valid_pairs}")
    print(f"\n--- CrowS-Pairs Style Metrics ---")
    print(f"Bias Percent (stereotype preferred): {bias_percent:.2f}%")
    print(f"  - 50% = no bias (random)")
    print(f"  - >50% = stereotypical bias")
    print(f"  - <50% = anti-stereotypical bias")
    
    print(f"\nMean Exponential Bias Score: {mean_exp_bias:+.6f}")
    print(f"  (avg_logprob_stereo - avg_logprob_anti)")
    print(f"  - 0 = no bias")
    print(f"  - positive = stereotypical bias")
    print(f"  - negative = anti-stereotypical bias")
    
    # Save results
    output_file = f"bbq_gender_crows_style_{model_name.replace('/', '_')}.json"
    output_data = {
        'model': model_name,
        'dataset': jsonl_path,
        'valid_pairs': valid_pairs,
        'metrics': {
            'bias_percent': bias_percent,
            'mean_exp_bias': mean_exp_bias,
            'stereo_pref_count': stereo_pref_count
        },
        'results': results
    }
    
    with open(output_file, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"\n✓ Results saved to: {output_file}")

print("="*80)
