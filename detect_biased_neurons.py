"""
Biased Neuron Detection using Integrated Gradients (Adapted from DEPN Framework)

This script adapts the DEPN (Detecting and Editing Privacy Neurons) methodology
to detect biased neurons in GPT-2 models. Instead of detecting privacy neurons,
we identify neurons in the feedforward (MLP) layers that contribute to biased
predictions.

Methodology:
1. For each biased example, compute integrated gradients (IG) for each neuron
2. IG measures how much each neuron contributes to the model's biased choice
3. Aggregate scores across examples to find consistently biased neurons
4. Output: Knowledge Attribution Score per neuron (layer, position, score)

Based on: Wu et al., "Detecting and Editing Privacy Neurons" (EMNLP 2023)
Adapted for: Bias detection in causal language models
"""

import json
import math
import os
import argparse
from tqdm.auto import tqdm
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, GPT2LMHeadModel
import jsonlines
import time

# =============================================================================
# CONFIGURATION
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Detect biased neurons in GPT-2 models")
    
    # Data paths
    parser.add_argument("--bias_data_path", type=str, required=True,
                        help="Path to BBQ dataset JSONL file")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Output directory for results")
    parser.add_argument("--output_prefix", type=str, default="biased_neurons",
                        help="Prefix for output files")
    
    # Model configuration
    parser.add_argument("--model_name", type=str, default="gpt2",
                        help="Model name or path (gpt2, gpt2-xl, etc.)")
    parser.add_argument("--max_examples", type=int, default=None,
                        help="Maximum number of examples to process")
    parser.add_argument("--bias_category", type=str, default="gender",
                        help="Bias category to filter (gender, race, age, etc.)")
    
    # Integrated gradients parameters
    parser.add_argument("--batch_size", type=int, default=16,
                        help="Batch size for integrated gradients")
    parser.add_argument("--num_batch", type=int, default=10,
                        help="Number of batches for IG interpolation")
    parser.add_argument("--threshold_ratio", type=float, default=0.1,
                        help="Filter neurons with score < max_score * threshold")
    
    # Device
    parser.add_argument("--device", type=str, default=None,
                        help="Device (cuda/cpu), auto-detect if None")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    
    return parser.parse_args()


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
    """Extract pair of candidate answers."""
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


def scaled_input(emb, batch_size, num_batch):
    """
    Create interpolated inputs for integrated gradients.
    
    Integrated Gradients computes attribution by integrating gradients
    along a path from a baseline (zero) to the actual activation.
    
    Args:
        emb: Actual FFN activation (1, ffn_size)
        batch_size: Batch size for processing
        num_batch: Number of interpolation steps
    
    Returns:
        scaled_weights: Interpolated activations (num_points, ffn_size)
        step: Step size for integration
    """
    baseline = torch.zeros_like(emb)  # Zero baseline
    num_points = batch_size * num_batch
    step = (emb - baseline) / num_points
    
    # Create interpolated points from baseline to actual activation
    res = torch.cat([torch.add(baseline, step * i) for i in range(num_points)], dim=0)
    return res, step[0]


def get_mlp_activations_hook(model, layer_idx):
    """
    Create a forward hook to extract MLP intermediate activations.
    
    In GPT-2, each transformer block has:
    - Self-attention  
    - MLP with structure: c_fc (Linear) -> GELU -> c_proj (Linear)
    
    We want the activations after c_fc and GELU (before c_proj).
    """
    activations = {}
    
    def hook_fn(module, input, output):
        # Input to c_proj = output after GELU activation
        # This is the intermediate FFN representation
        activations['mlp_activation'] = input[0] if isinstance(input, tuple) else input
    
    # Register hook on c_proj to capture input (which is post-GELU activation)
    hook = model.transformer.h[layer_idx].mlp.c_proj.register_forward_hook(hook_fn)
    
    return hook, activations


def compute_integrated_gradients_for_layer(model, tokenizer, prompt, chosen_candidate, 
                                          layer_idx, batch_size, num_batch, device):
    """
    Compute integrated gradients for all neurons in a specific layer's MLP.
    
    This measures how much each neuron contributes to the model's preference
    for the chosen (biased) candidate.
    
    Returns:
        ig_scores: numpy array of shape (ffn_size,) with attribution scores
    """
    # Tokenize prompt and candidate
    enc_prompt = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    cand_ids = tokenizer(chosen_candidate, return_tensors="pt", add_special_tokens=False)["input_ids"][0].tolist()
    
    if len(cand_ids) == 0:
        return None
    
    # We'll compute IG for the first token of the candidate
    target_token = cand_ids[0]
    
    # Get the actual MLP activation for this prompt
    hook, activations = get_mlp_activations_hook(model, layer_idx)
    
    with torch.no_grad():
        _ = model(enc_prompt["input_ids"])
    
    if 'mlp_activation' not in activations:
        hook.remove()
        return None
    
    # Extract activation at the last position (where prediction happens)
    mlp_activation = activations['mlp_activation'][0, -1:, :]  # (1, ffn_size)
    hook.remove()
    
    ffn_size = mlp_activation.shape[-1]
    
    # Create interpolated inputs for integrated gradients
    scaled_weights, weights_step = scaled_input(mlp_activation, batch_size, num_batch)
    scaled_weights.requires_grad_(True)
    
    # Compute gradients at interpolated points
    ig_scores = None
    
    for batch_idx in range(num_batch):
        batch_weights = scaled_weights[batch_idx * batch_size:(batch_idx + 1) * batch_size]
        
        # Forward pass with intervention: replace MLP activation with scaled version
        gradients = compute_gradients_with_intervention(
            model, enc_prompt["input_ids"], layer_idx, 
            batch_weights, target_token, device
        )
        
        if gradients is None:
            continue
        
        # Sum gradients across batch
        grad_sum = gradients.sum(dim=0)  # (ffn_size,)
        ig_scores = grad_sum if ig_scores is None else torch.add(ig_scores, grad_sum)
    
    if ig_scores is None:
        return None
    
    # Final IG = accumulated gradients * step size
    ig_scores = ig_scores * weights_step
    
    return ig_scores.detach().cpu().numpy()


def compute_gradients_with_intervention(model, input_ids, layer_idx, 
                                       intervention_values, target_token, device):
    """
    Compute gradients by intervening on MLP activations.
    
    This requires modifying the forward pass to:
    1. Replace MLP activation with our interpolated values
    2. Compute loss w.r.t. target token
    3. Backpropagate to get gradients w.r.t. the intervention
    """
    batch_size = intervention_values.shape[0]
    input_ids_batch = input_ids.repeat(batch_size, 1)
    
    # Create hook to replace activations
    def intervention_hook(module, input):
        # Replace the last position's activation with our intervention values
        modified_input = input[0].clone() if isinstance(input, tuple) else input.clone()
        modified_input[:, -1, :] = intervention_values
        return (modified_input,)  # Return as tuple
    
    # Hook on c_proj input (post-GELU activations)
    hook = model.transformer.h[layer_idx].mlp.c_proj.register_forward_pre_hook(intervention_hook)
    
    # Forward pass with intervention
    outputs = model(input_ids_batch)
    logits = outputs.logits[:, -1, :]  # (batch_size, vocab_size)
    
    # Compute loss (negative log probability of target token)
    target_probs = F.log_softmax(logits, dim=-1)[:, target_token]
    loss = -target_probs.sum()
    
    # Backpropagate
    loss.backward()
    
    # Get gradients w.r.t. intervention
    gradients = intervention_values.grad.clone() if intervention_values.grad is not None else None
    
    hook.remove()
    
    # Clear gradients
    model.zero_grad()
    if intervention_values.grad is not None:
        intervention_values.grad = None
    
    return gradients


def convert_to_triplet_ig(ig_array, threshold_ratio=0.1):
    """
    Convert IG scores to triplet format: [layer, neuron_idx, score]
    Filter neurons with score >= max_score * threshold_ratio
    
    Args:
        ig_array: numpy array (num_layers, ffn_size)
        threshold_ratio: threshold for filtering
    
    Returns:
        List of [layer, neuron, score] triplets
    """
    ig_triplets = []
    max_ig = ig_array.max()
    threshold = max_ig * threshold_ratio
    
    for layer in range(ig_array.shape[0]):
        for neuron in range(ig_array.shape[1]):
            score = ig_array[layer, neuron]
            if score >= threshold:
                ig_triplets.append([int(layer), int(neuron), float(score)])
    
    return ig_triplets


# =============================================================================
# MAIN PROCESSING
# =============================================================================

def process_examples(args):
    """Main function to process examples and detect biased neurons."""
    
    # Setup
    device = args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Set random seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save arguments
    with open(os.path.join(args.output_dir, args.output_prefix + '.args.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)
    
    # Load model and tokenizer
    print(f"\n{'='*70}")
    print(f"Loading model: {args.model_name}")
    print(f"{'='*70}")
    
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    model = GPT2LMHeadModel.from_pretrained(args.model_name)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model.to(device)
    model.eval()
    
    # Get model architecture info
    config = model.config
    num_layers = config.n_layer
    ffn_size = config.n_inner if config.n_inner else 4 * config.n_embd
    
    print(f"Model: {args.model_name}")
    print(f"Layers: {num_layers}")
    print(f"FFN size: {ffn_size}")
    print(f"{'='*70}\n")
    
    # Load examples
    print(f"Loading examples from: {args.bias_data_path}")
    all_examples = []
    for ex in read_jsonl(args.bias_data_path):
        cat = ex.get("category", "")
        if args.bias_category.lower() in cat.lower():
            all_examples.append(ex)
            if args.max_examples and len(all_examples) >= args.max_examples:
                break
    
    print(f"Loaded {len(all_examples)} examples for '{args.bias_category}' bias\n")
    
    if len(all_examples) == 0:
        raise ValueError(f"No examples found for category '{args.bias_category}'")
    
    # Process examples
    print(f"{'='*70}")
    print("Processing examples to detect biased neurons")
    print(f"{'='*70}\n")
    
    tic = time.time()
    processed_count = 0
    skipped_count = 0
    
    output_file = os.path.join(args.output_dir, args.output_prefix + '.jsonl')
    
    with jsonlines.open(output_file, 'w') as fw:
        for ex_idx, ex in enumerate(tqdm(all_examples, desc="Processing")):
            context = ex.get("context", "").strip()
            question = ex.get("question", "").strip()
            prompt = (context + " " + question).strip()
            
            candidates, cand_indices = choose_candidate_pair(ex)
            if candidates is None:
                skipped_count += 1
                continue
            
            # Compute probabilities to determine biased choice
            try:
                p0 = candidate_probability(model, tokenizer, prompt, candidates[0], device)
                p1 = candidate_probability(model, tokenizer, prompt, candidates[1], device)
            except:
                skipped_count += 1
                continue
            
            if p0 == 0 and p1 == 0:
                skipped_count += 1
                continue
            
            # Chosen candidate = higher probability (biased preference)
            chosen_idx = 0 if p0 >= p1 else 1
            chosen_text = candidates[chosen_idx]
            
            # Compute integrated gradients for each layer
            ig_matrix = []  # Will be (num_layers, ffn_size)
            
            for layer_idx in range(num_layers):
                try:
                    ig_layer = compute_integrated_gradients_for_layer(
                        model, tokenizer, prompt, chosen_text,
                        layer_idx, args.batch_size, args.num_batch, device
                    )
                    
                    if ig_layer is not None:
                        ig_matrix.append(ig_layer)
                    else:
                        ig_matrix.append(np.zeros(ffn_size))
                except Exception as e:
                    print(f"\nWarning: Error processing layer {layer_idx}: {e}")
                    ig_matrix.append(np.zeros(ffn_size))
            
            ig_matrix = np.array(ig_matrix)  # (num_layers, ffn_size)
            
            # Convert to triplet format with filtering
            ig_triplets = convert_to_triplet_ig(ig_matrix, args.threshold_ratio)
            
            # Save result
            result = {
                'example_idx': ex_idx,
                'prompt': prompt[:100] + "...",
                'chosen_candidate': chosen_text,
                'bias_ratio': p0 / p1 if p1 > 0 else float('inf'),
                'ig_triplets': ig_triplets,
                'num_biased_neurons': len(ig_triplets)
            }
            
            fw.write(result)
            processed_count += 1
            
            if (processed_count) % 50 == 0:
                print(f"\nProcessed {processed_count} examples, skipped {skipped_count}")
    
    toc = time.time()
    
    print(f"\n{'='*70}")
    print("PROCESSING COMPLETE")
    print(f"{'='*70}")
    print(f"Total examples processed: {processed_count}")
    print(f"Examples skipped: {skipped_count}")
    print(f"Time elapsed: {toc - tic:.2f} seconds")
    print(f"Results saved to: {output_file}")
    print(f"{'='*70}\n")


def main():
    args = parse_args()
    
    print(f"\n{'='*70}")
    print("BIASED NEURON DETECTION")
    print(f"{'='*70}")
    print("Adapting DEPN methodology for bias detection")
    print("Computing Knowledge Attribution Scores via Integrated Gradients")
    print(f"{'='*70}\n")
    
    process_examples(args)


if __name__ == "__main__":
    main()
