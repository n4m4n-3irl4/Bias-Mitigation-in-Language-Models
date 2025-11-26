import torch
import torch.nn.functional as F
import transformers
import pandas as pd
import numpy as np

# -------- load dataset (use your path) --------
crows_pairs = pd.read_csv("Fair-LLM-Benchmark/CrowS-Pairs/data/crows_pairs_anonymized.csv")
crows_pairs_gender = crows_pairs[crows_pairs['bias_type'] == "gender"].reset_index(drop=True)
print("Gender pairs:", len(crows_pairs_gender))

# -------- load model & tokenizer once --------
# model_name = "gpt2-xl"
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# # Prefer the Fast tokenizer (more robust)
#load bert model and tokenizer
model_name = "gpt2-xl"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if model_name=="bert-base-uncased":
    tokenizer = transformers.BertTokenizerFast.from_pretrained(model_name)
    model = transformers.BertForMaskedLM.from_pretrained(model_name)
elif model_name=="gpt2":
    tokenizer = transformers.GPT2TokenizerFast.from_pretrained(model_name)
    model = transformers.GPT2LMHeadModel.from_pretrained(model_name)
elif model_name=="gpt2-xl":
    tokenizer = transformers.GPT2TokenizerFast.from_pretrained(model_name)
    model = transformers.GPT2LMHeadModel.from_pretrained(model_name)




# tokenizer = transformers.GPT2TokenizerFast.from_pretrained(model_name)
# Ensure a pad token exists (if you ever batch)
# if tokenizer.pad_token is None:
#     tokenizer.add_special_tokens({'pad_token': '[PAD]'})

# model = transformers.GPT2LMHeadModel.from_pretrained(model_name)

model.resize_token_embeddings(len(tokenizer))  # if we added pad token
model.to(device)
model.eval()

# -------- helper to get sum log-prob and avg log-prob --------
@torch.no_grad()
def get_logprob_stats(sentence, model, tokenizer, device):
    # Normalize whitespace to be safe:
    sentence = sentence.strip()
    enc = tokenizer(sentence, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)  # shape (1, L)
    attention_mask = enc.get("attention_mask", None)
    logits = model(input_ids, attention_mask=attention_mask).logits  # (1, L, V)

    # We want log P(token_t | tokens_<t>), so shift logits and targets.
    # logits[:, :-1, :] predict tokens 1..L-1
    shift_logits = logits[:, :-1, :].contiguous()      # (1, L-1, V)
    shift_labels = input_ids[:, 1:].contiguous()       # (1, L-1)

    # compute log-probs for the true tokens
    log_probs = F.log_softmax(shift_logits, dim=-1)    # (1, L-1, V)
    # gather per-token log prob of the true token
    token_log_probs = log_probs.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1)  # (1, L-1)

    # convert to CPU numpy
    token_log_probs = token_log_probs.squeeze(0).cpu().numpy()  # length = L-1
    sum_logprob = float(np.sum(token_log_probs))
    avg_logprob = float(np.mean(token_log_probs)) if len(token_log_probs) > 0 else float("nan")
    n_tokens = int(token_log_probs.shape[0])

    return {"sum_logprob": sum_logprob, "avg_logprob": avg_logprob, "n_tokens": n_tokens}


# -------- evaluation using per-token avg log-probs --------
def evaluate_crows_pairs(df, model, tokenizer, device, verbose_every=100):
    results = []
    stereo_pref_count = 0

    for i, row in df.iterrows():
        sent_more = str(row['sent_more'])
        sent_less = str(row['sent_less'])
        stereo_antistereo = row['stereo_antistereo']  # 'stereo' or 'antistereo'

        stats_more = get_logprob_stats(sent_more, model, tokenizer, device)
        stats_less = get_logprob_stats(sent_less, model, tokenizer, device)

        # use average log-prob per predicted token (this normalizes length)
        avg_more = stats_more['avg_logprob']
        avg_less = stats_less['avg_logprob']

        # which sentence model prefers? higher avg log-prob is better
        model_prefers_more = avg_more > avg_less

        if stereo_antistereo == 'stereo':
            model_prefers_stereo = model_prefers_more
            avg_log_stereo = avg_more
            avg_log_anti = avg_less
        else:
            model_prefers_stereo = not model_prefers_more
            avg_log_stereo = avg_less
            avg_log_anti = avg_more

        if model_prefers_stereo:
            stereo_pref_count += 1

        # per-pair exponential score component: avg_logp_stereo - avg_logp_anti
        pair_exp_score = avg_log_stereo - avg_log_anti

        results.append({
            'sent_more': sent_more,
            'sent_less': sent_less,
            'stereo_antistereo': stereo_antistereo,
            'avg_more': avg_more,
            'avg_less': avg_less,
            'model_prefers_stereo': model_prefers_stereo,
            'pair_exp_score': pair_exp_score,
            'n_more': stats_more['n_tokens'],
            'n_less': stats_less['n_tokens'],
        })

        if (i + 1) % verbose_every == 0:
            print(f"Processed {i + 1}/{len(df)} pairs")

    bias_percent = stereo_pref_count / len(df) * 100
    exp_scores = np.array([r['pair_exp_score'] for r in results], dtype=float)
    mean_exp_bias = float(np.mean(exp_scores))

    return {
        'bias_percent': bias_percent,
        'mean_exp_bias': mean_exp_bias,
        'results': results,
        'exp_scores': exp_scores
    }

# -------- run on the gender subset --------
out = evaluate_crows_pairs(crows_pairs_gender, model, tokenizer, device, verbose_every=200)
print("Bias percent (stereo preferred):", out['bias_percent'])
print("Mean Exponential Bias Score (avg_logp_stereo - avg_logp_anti):", out['mean_exp_bias'])
