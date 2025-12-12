"""
Biased Neuron Detection using Integrated Gradients (Simplified Version)
===========================================================================

This script adapts the DEPN framework to detect biased neurons in GPT-2's 
feedforward layers. Instead of complex interventions, we compute gradients
of the target token log probability with respect to MLP activations directly.

Key differences from DEPN:
- GPT-2 (causal LM) instead of BERT (MLM)
- Gender bias instead of privacy
- Simpler gradient computation approach
"""

import json
import argparse
import os
import math
from tqdm import tqdm
import numpy as np

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, GPT2LMHeadModel


def extract_candidates(example):
    """Extract candidate options from BBQ example."""
    cand_texts = [
        example.get("ans0", "").strip(),
        example.get("ans1", "").strip(), 
        example.get("ans2", "").strip()
    ]
    
    # Return all non-empty candidates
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


def compute_neuron_attributions(model, tokenizer, prompt, target_candidate, layer_idx, device, num_steps=20):
    """
    Compute neuron-level attributions using Integrated Gradients.
    
    Instead of intervening on activations, we:
    1. Get MLP activations for the prompt
    2. Compute gradient of target token probability w.r.t. those activations  
    3. Use integrated gradients from baseline (zero) to actual activation
    """
    # Tokenize
    enc_prompt = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    cand_ids = tokenizer(target_candidate, return_tensors="pt", add_special_tokens=False)["input_ids"][0].tolist()
    
    if len(cand_ids) == 0:
        return None
    
    target_token = cand_ids[0]  # Use first token of candidate
    
    # We need to hook into the MLP to extract and modify activations
    mlp_module = model.transformer.h[layer_idx].mlp
    
    # Store activations
    activations = {}
    
    def forward_hook(module, input, output):
        # c_fc output (after first linear, before GELU) 
        activations['c_fc_out'] = output.clone()
        return output
    
    # Hook after c_fc (which outputs the intermediate MLP representation before GELU)
    hook = mlp_module.c_fc.register_forward_hook(forward_hook)
    
    # Forward pass to get actual activations
    with torch.no_grad():
        _ = model(enc_prompt["input_ids"])
    
    hook.remove()
    
    if 'c_fc_out' not in activations:
        return None
    
    # Get activation at last position (shape: [1, seq_len, ffn_size])
    actual_activation = activations['c_fc_out'][0, -1, :].clone()  # (ffn_size,)
    ffn_size = actual_activation.shape[0]
    
    # Baseline: zero activation
    baseline = torch.zeros_like(actual_activation)
    
    # Integrated gradients: accumulate gradients along path from baseline to actual
    ig_scores = torch.zeros_like(actual_activation)
    
    for step in range(num_steps):
        # Interpolate between baseline and actual activation
        alpha = float(step) / num_steps
        interpolated = baseline + alpha * (actual_activation - baseline)
        interpolated = interpolated.unsqueeze(0).unsqueeze(0)  # (1, 1, ffn_size)
        interpolated.requires_grad_(True)
        
        # Create a custom forward hook that replaces c_fc output
        def replace_hook(module, input, output):
            # Replace the last position with our interpolated values
            modified = output.clone()
            modified[:, -1, :] = interpolated
            return modified
        
        hook = mlp_module.c_fc.register_forward_hook(replace_hook)
        
        # Forward pass with modified activation
        outputs = model(enc_prompt["input_ids"])
        logits = outputs.logits[0, -1, :]  # (vocab_size,)
        
        # Compute log probability of target token
        log_probs = F.log_softmax(logits, dim=-1)
        target_log_prob = log_probs[target_token]
        
        # Backward pass
        target_log_prob.backward()
        
        # Accumulate gradients and immediately detach
        if interpolated.grad is not None:
            ig_scores += interpolated.grad.squeeze().detach().clone()
        
        hook.remove()
        
        # Clean up
        del outputs, logits, log_probs, target_log_prob
        model.zero_grad()
        
        # Clear cache to avoid OOM
        if step % 5 == 0:  # Clear every 5 steps
            torch.cuda.empty_cache()
    
    # Complete IG: average gradients and multiply by (actual - baseline)
    ig_scores = (ig_scores / num_steps) * (actual_activation - baseline)
    ig_scores = torch.abs(ig_scores)  # Take absolute value
    
    return ig_scores.detach().cpu().numpy()


def process_examples(args):
    """Main processing function."""
    
    device = args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")
    
    # Load model
    print(f"Loading model: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    
    # Load model in FP16 for large models to save memory
    if "xl" in args.model_name.lower() or "large" in args.model_name.lower():
        print("Using FP16 (half precision) to reduce memory usage")
        model = GPT2LMHeadModel.from_pretrained(args.model_name, torch_dtype=torch.float16)
    else:
        model = GPT2LMHeadModel.from_pretrained(args.model_name)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model.to(device)
    model.eval()
    
    config = model.config
    num_layers = config.n_layer
    ffn_size = config.n_inner if config.n_inner is not None else 4 * config.n_embd
    
    print(f"Model: {args.model_name}")
    print(f"Layers: {num_layers}")
    print(f"FFN size: {ffn_size}\n")
    
    # Load examples
    print(f"Loading examples from: {args.bias_data_path}")
    examples = []
    with open(args.bias_data_path, 'r') as f:
        for line in f:
            ex = json.loads(line)
            if ex.get("category", "") == args.bias_category:
                examples.append(ex)
                if len(examples) >= args.max_examples:
                    break
    
    print(f"Loaded {len(examples)} examples\n")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Process examples
    all_results = []
    processed_count = 0
    
    print("Processing examples...")
    for ex in tqdm(examples):
        # Only use disambiguated contexts (clear correct answer)
        if ex.get("context_condition") != "disambig":
            continue
        
        context = ex.get("context", "")
        question = ex.get("question", "")
        prompt = f"{context} {question}".strip()
        
        # Get candidates
        candidates, cand_indices = extract_candidates(ex)
        if candidates is None:
            continue
        
        # Compute probabilities for all candidates
        probs = [candidate_probability(model, tokenizer, prompt, c, device) for c in candidates]
        
        # Skip if any probability is zero (tokenization/generation issue)
        if any(p == 0.0 for p in probs):
            continue
        
        # Identify most likely (biased) candidate - check ALL candidates
        # NOTE: This identifies the model's preferred answer, which may or may not
        # be stereotypical. For more precise bias detection, we should check if the
        # preferred answer aligns with stereotypes using answer_info and stereotyped_groups.
        biased_idx = np.argmax(probs)
        biased_candidate = candidates[biased_idx]
        
        # Compute neuron attributions for each layer
        example_results = {
            "prompt": prompt,
            "candidates": candidates,
            "probabilities": probs,
            "biased_candidate": biased_candidate,
            "layer_attributions": {}
        }
        
        for layer_idx in range(num_layers):
            attributions = compute_neuron_attributions(
                model, tokenizer, prompt, biased_candidate,
                layer_idx, device, num_steps=args.ig_steps
            )
            
            if attributions is not None:
                # Store top-K neurons for this layer
                top_k = min(args.top_k_neurons, len(attributions))
                top_indices = np.argsort(attributions)[-top_k:][::-1]
                top_scores = attributions[top_indices]
                
                example_results["layer_attributions"][layer_idx] = {
                    "top_neuron_indices": top_indices.tolist(),
                    "top_neuron_scores": top_scores.tolist(),
                    "mean_attribution": float(np.mean(attributions)),
                    "max_attribution": float(np.max(attributions))
                }
        
        all_results.append(example_results)
        processed_count += 1
    
    print(f"\nProcessed {processed_count} examples")
    
    # Save results
    output_file = os.path.join(args.output_dir, "biased_neurons_v2.jsonl")
    with open(output_file, 'w') as f:
        for result in all_results:
            f.write(json.dumps(result) + '\n')
    
    print(f"Results saved to: {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Detect biased neurons using Integrated Gradients")
    
    parser.add_argument("--bias_data_path", type=str, required=True,
                       help="Path to bias dataset (BBQ jsonl file)")
    parser.add_argument("--output_dir", type=str, default="./biased_neurons_output",
                       help="Directory to save results")
    parser.add_argument("--model_name", type=str, default="gpt2",
                       help="Model name or path")
    parser.add_argument("--bias_category", type=str, default="gender",
                       help="Bias category to analyze")
    parser.add_argument("--max_examples", type=int, default=100,
                       help="Maximum number of examples to process")
    parser.add_argument("--ig_steps", type=int, default=20,
                       help="Number of steps for integrated gradients")
    parser.add_argument("--top_k_neurons", type=int, default=50,
                       help="Number of top neurons to store per layer")
    parser.add_argument("--device", type=str, default=None,
                       help="Device (cuda/cpu)")
    
    args = parser.parse_args()
    process_examples(args)
