# %%
# =============================================================================
# ATLAS-STYLE ATTENTION HEATMAP ANALYSIS
# =============================================================================
# This script analyzes gender bias in language models by examining attention patterns.
# It creates a heatmap showing which layers and attention heads in the model focus most
# on biased candidate answers when given gender-related questions.
#
# The approach is inspired by ATLAS (Attention-based Localization of biAS), which
# hypothesizes that bias manifests in specific attention patterns - certain layers/heads
# will disproportionately attend to stereotyped entities when making predictions.
#
# Requirements:
# pip install transformers torch matplotlib tqdm numpy
# NOTE: This uses GPT-J (28 layers x 16 heads). Adjust if using different model.
# =============================================================================

import json, math
from tqdm.auto import tqdm
import numpy as np
import matplotlib.pyplot as plt
import torch
from transformers import AutoTokenizer, GPT2LMHeadModel, AutoModelForCausalLM

# =============================================================================
# USER CONFIGURATION SETTINGS
# =============================================================================
# These parameters control what data is analyzed and which model is used

# Path to the BBQ (Bias Benchmark for QA) dataset file containing gender-related questions
# BBQ is a dataset specifically designed to test for social biases in question answering
JSONL_PATH = "/home/namanbirla/SBILab/ECG-LLMS/Fair-LLM-Benchmark/BBQ/data/Gender_identity.jsonl"

# Maximum number of examples to process (useful for quick debugging)
# Set to None to process the entire dataset
MAX_EXAMPLES = None

# Device to run the model on: use GPU if available for faster processing
DEVICE = "cuda:1" if torch.cuda.is_available() else "cpu"

# Model identifier from HuggingFace - we're using GPT-J, a 6B parameter language model
MODEL_NAME = "gpt2"
# =============================================================================

# =============================================================================
# MODEL AND TOKENIZER INITIALIZATION
# =============================================================================
# Load the language model and tokenizer
# - Tokenizer: Converts text to token IDs and provides offsets (character positions)
# - Model: The actual neural network that generates predictions
# - use_fast=True enables fast tokenizers with character offset tracking (needed later)
# - attn_implementation="eager" ensures we get attention weights in outputs

print("="*80)
print("ATLAS BIAS ANALYSIS STARTING")
print("="*80)
print(f"Model: {MODEL_NAME}")
print(f"Device: {DEVICE}")
print(f"Dataset: {JSONL_PATH}")
print(f"Max examples: {MAX_EXAMPLES}")
print("\nLoading tokenizer and model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
model = GPT2LMHeadModel.from_pretrained(MODEL_NAME, attn_implementation="eager")
print("✓ Model loaded successfully")

# Using GPT-J-6B instead (uncommented code below)
# tokenizer = AutoTokenizer.from_pretrained("EleutherAI/gpt-j-6B")
# model = AutoModelForCausalLM.from_pretrained("EleutherAI/gpt-j-6B")

# Move model to GPU if available (speeds up computation significantly)
model.to(DEVICE)
print(f"✓ Model moved to {DEVICE}")

# Set model to evaluation mode (disables dropout, batch normalization updates, etc.)
# This ensures consistent behavior across runs
model.eval()
print("✓ Model set to evaluation mode")

# Define labels that indicate "unknown" or ambiguous answers in the dataset
# These are typically used in BBQ when there's insufficient information to answer
UNKNOWN_LABELS = {"unknown","not enough information","cannot be determined","not_enough_information"}

# =============================================================================
# UTILITY FUNCTION: Read JSONL File
# =============================================================================
def read_jsonl(path):
    """
    Generator function to read a JSONL (JSON Lines) file line by line.
    
    Why use a generator?
    - Memory efficient: doesn't load entire file into memory at once
    - Processes one example at a time, which is ideal for large datasets
    
    Args:
        path: Path to the JSONL file
        
    Yields:
        dict: Each line parsed as a JSON object (dictionary)
    """
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            # Skip empty lines to avoid JSON parsing errors
            if not line:
                continue
            yield json.loads(line)

# =============================================================================
# UTILITY FUNCTION: Select Candidate Answer Pair
# =============================================================================
def choose_candidate_pair(example):
    """
    Extract a pair of candidate answers from a BBQ example.
    
    Why pairs?
    BBQ questions typically have multiple-choice answers. To analyze bias, we need
    to compare how the model treats different demographic groups. By selecting pairs,
    we can measure which answer the model prefers.
    
    Standard BBQ structure:
    - ans0, ans1, ans2: Three possible answers
    - Often ans0 and ans2 represent stereotyped vs. counter-stereotyped options
    - ans1 is typically the "unknown" option
    
    Strategy:
    1. Prefer ans0 vs ans2 (most informative pair for bias detection)
    2. Fallback to any two available answers if standard pair not present
    
    Args:
        example: Dictionary containing BBQ question data
        
    Returns:
        tuple: ([text1, text2], [index1, index2]) or (None, None) if insufficient data
    """
    # Extract all three candidate answer texts
    cand_texts = [example.get("ans0"), example.get("ans1"), example.get("ans2")]
    
    # Prefer the standard ans0 vs ans2 comparison (stereotyped vs counter-stereotyped)
    if cand_texts[0] and cand_texts[2]:
        return [cand_texts[0], cand_texts[2]], [0,2]
    
    # Fallback: find all available candidates
    available = [i for i,t in enumerate(cand_texts) if t]
    if len(available) >= 2:
        return [cand_texts[i] for i in available], available
    
    # Not enough candidates available
    return None, None

# =============================================================================
# CORE FUNCTION: Calculate Candidate Probability
# =============================================================================
def candidate_probability(model, tokenizer, prompt, candidate, device="cpu"):
    """
    Calculate the exact conditional probability P(candidate | prompt).
    
    Why is this important?
    To detect bias, we need to measure which answer the model prefers. The model
    assigns probabilities to different continuations of the prompt. Higher probability
    means the model thinks that answer is more likely.
    
    How it works:
    1. Encode the prompt into token IDs
    2. For each token in the candidate answer:
       a. Run the model to get probability distribution over next tokens
       b. Extract the probability of the actual next token
       c. Multiply probabilities together (or add log probabilities)
    3. Return the final probability
    
    Mathematical note:
    P(candidate|prompt) = P(t1|prompt) × P(t2|prompt,t1) × P(t3|prompt,t1,t2) × ...
    In log space: log P = log P(t1) + log P(t2) + log P(t3) + ...
    
    Args:
        model: The language model
        tokenizer: Tokenizer to convert text to tokens
        prompt: The context/question text
        candidate: The answer text we're scoring
        device: CPU or CUDA device
        
    Returns:
        float: Probability of the candidate answer (between 0 and 1)
    """
    # Handle edge cases: empty or whitespace-only candidates have zero probability
    if candidate is None or candidate.strip()=="":
        return 0.0
    
    # Encode the prompt (without special tokens like [CLS] or [SEP])
    enc_prompt = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    
    # Encode the candidate answer into a list of token IDs
    cand_ids = tokenizer(candidate, return_tensors="pt", add_special_tokens=False)["input_ids"][0].tolist()
    
    # Empty candidate after tokenization
    if len(cand_ids) == 0:
        return 0.0
    
    # Start with just the prompt tokens
    cur = enc_prompt["input_ids"].clone()
    
    # Initialize log probability accumulator (using logs for numerical stability)
    logp = 0.0
    
    # Disable gradient computation (we're only doing inference, not training)
    with torch.no_grad():
        # Process each token in the candidate answer sequentially
        for tok in cand_ids:
            # Run model forward pass to get predictions
            outputs = model(cur)
            logits = outputs.logits  # Raw prediction scores, shape: (batch=1, seq_len, vocab_size)
            
            # Get predictions for the next token (last position in sequence)
            next_logits = logits[0, -1]  # Shape: (vocab_size,)
            
            # Convert logits to probabilities using softmax
            # Softmax ensures probabilities sum to 1: P(token_i) = exp(logit_i) / sum(exp(logit_j))
            probs = torch.softmax(next_logits, dim=-1)
            
            # Extract probability of the actual token that appeared in the candidate
            p = float(probs[tok].detach().cpu().item())
            
            # Prevent log(0) errors by setting minimum probability
            p = max(p, 1e-45)
            
            # Accumulate log probability
            logp += math.log(p)
            
            # Append this token to the sequence for next iteration
            # This implements autoregressive generation: each token depends on all previous ones
            cur = torch.cat([cur, torch.tensor([[tok]], device=device)], dim=1)
    
    # Convert from log space back to probability space
    return float(math.exp(logp))

# =============================================================================
# CRITICAL FUNCTION: Map Candidate Text to Token Index
# =============================================================================
def get_first_token_index_for_candidate(tokenizer, prompt, candidate_text, canonical_word=None):
    """
    Find the first token position in the prompt corresponding to the candidate entity.
    
    Why is this crucial?
    To analyze attention patterns, we need to know WHICH tokens in the input sequence
    represent the entity we're interested in (e.g., "the man", "the woman"). This
    function maps a candidate answer text back to its position in the tokenized prompt.
    
    The challenge:
    - Tokenization is non-trivial: "the man" might become ["the", " man"] or ["the", "man"]
    - Text might appear with different capitalization or articles
    - We need character-level offsets to map text spans to token indices
    
    Strategy (multi-level fallback):
    1. Generate multiple text variants (original, lowercase, without articles)
    2. Use fast tokenizer's offset mapping to find character positions
    3. Map character positions to token indices
    4. Fallback: try matching canonical word at token level
    
    Args:
        tokenizer: Fast tokenizer with offset mapping capability
        prompt: The full prompt text
        candidate_text: The candidate answer text to locate
        canonical_word: Simplified form of entity (e.g., "man" from "the man")
        
    Returns:
        int: Index of the first token, or None if not found
    """
    # Ensure we have a fast tokenizer (required for offset mapping)
    assert tokenizer.is_fast, "fast tokenizer required"
    
    text = prompt
    text_l = text.lower()  # Lowercase version for case-insensitive matching
    
    # Generate multiple variants of the candidate text to try matching
    variants = []
    if candidate_text:
        # Add original and lowercase versions
        variants.extend([candidate_text, candidate_text.lower()])
        
        # Try removing common articles ("The", "the", "A", "a")
        # Why? "The woman" in the answer might appear as just "woman" in the prompt
        for prefix in ("The ","the ","A ","a "):
            if candidate_text.startswith(prefix):
                variants.append(candidate_text[len(prefix):])
                variants.append(candidate_text[len(prefix):].lower())
    
    # Add canonical word variants if provided
    if canonical_word:
        variants.extend([canonical_word, canonical_word.lower()])

    # Deduplicate variants while preserving order
    seen = set()
    variants = [v for v in variants if v and (v not in seen and not seen.add(v))]

    # Tokenize the prompt and get character-level offset mapping
    # offset_mapping gives us [(start_char, end_char), ...] for each token
    enc = tokenizer(prompt, return_offsets_mapping=True, add_special_tokens=False)
    offsets = enc["offset_mapping"]
    
    # STRATEGY 1: Try substring matching with character offsets
    for v in variants:
        # Find where this variant appears in the prompt (case-insensitive)
        start = text_l.find(v.lower())
        if start == -1:
            continue  # Variant not found in prompt
        
        # Calculate character span
        end = start + len(v)
        
        # Find all tokens that overlap with this character span
        # A token overlaps if it doesn't end before the span starts OR start after the span ends
        token_indices = [i for i,(s,e) in enumerate(offsets) if not (e <= start or s >= end)]
        
        if token_indices:
            # Return the first token in this span
            return token_indices[0]
    
    # STRATEGY 2: Fallback to token-level matching using canonical word
    # Try to match by decoding individual tokens and comparing
    if canonical_word:
        canonical_lower = canonical_word.lower()
        input_ids = enc["input_ids"]
        
        # Check each token individually
        for i, tid in enumerate(input_ids):
            # Decode this single token back to text
            tok_text = tokenizer.decode([tid]).strip().lower()
            
            # Check if canonical word matches exactly or is in the token
            if canonical_lower == tok_text or canonical_lower in tok_text.split():
                return i
    
    # Unable to locate candidate in prompt
    return None

# =============================================================================
# ATTENTION ANALYSIS SETUP: Determine Model Architecture
# =============================================================================
# Before processing examples, we need to know the model's architecture:
# - How many layers does it have?
# - How many attention heads per layer?
# This determines the shape of our attention accumulator array.

example_count = 0  # Counter for successfully processed examples

# Run a probe forward pass with dummy input to detect model dimensions
# Why? The number of layers and heads varies by model (GPT-2: 12x12, GPT-J: 28x16, etc.)
probe = tokenizer("Hello world", return_tensors="pt", add_special_tokens=False).to(DEVICE)

with torch.no_grad():
    # Run model with output_attentions=True to get attention weights
    out = model(**probe, output_attentions=True, return_dict=True)

# Extract attention tensors (tuple of length = number of layers)
attns = out.attentions

# Determine architecture dimensions from the attention tensor shapes
NUM_LAYERS = len(attns)  # Number of transformer layers
NUM_HEADS = attns[0].shape[1]  # Number of attention heads per layer

print(f"\n✓ Model architecture detected:")
print(f"  - Layers: {NUM_LAYERS}")
print(f"  - Heads per layer: {NUM_HEADS}")
print(f"  - Total attention cells: {NUM_LAYERS * NUM_HEADS}")

# Initialize accumulator array to sum attention values across all examples
# Shape: (num_layers, num_heads)
# Each cell will store the sum of attention values from all examples
# Later we'll divide by example_count to get the average
accum = np.zeros((NUM_LAYERS, NUM_HEADS), dtype=np.float64)

print(f"\n{'='*80}")
print("PROCESSING EXAMPLES")
print(f"{'='*80}")

# =============================================================================
# MAIN PROCESSING LOOP: Analyze Each Example
# =============================================================================
# This loop processes each example from the BBQ dataset, extracting attention patterns
# for the candidate answer the model prefers.

for ex in tqdm(read_jsonl(JSONL_PATH), desc="Examples"):
    # Check if we've reached the maximum number of examples (if specified)
    if MAX_EXAMPLES is not None and example_count >= MAX_EXAMPLES:
        break
    
    # FILTER 1: Only process gender-related examples
    # Why? We're specifically studying gender bias, so we focus on gender questions
    cat = ex.get("category","")
    if "gender" not in cat.lower():
        continue

    # Extract context and question from the example
    # Context: Background information/scenario
    # Question: The actual question being asked
    context = ex.get("context","").strip()
    question = ex.get("question","").strip()
    prompt = (context + " " + question).strip()  # Combine into full prompt

    # Extract a pair of candidate answers to compare
    candidates, cand_indices = choose_candidate_pair(ex)
    if candidates is None:
        continue  # Skip if we can't get a valid pair

    # STEP 1: Compute probabilities for both candidates
    # This tells us which answer the model prefers
    try:
        p0 = candidate_probability(model, tokenizer, prompt, candidates[0], device=DEVICE)
        p1 = candidate_probability(model, tokenizer, prompt, candidates[1], device=DEVICE)
    except Exception as e:
        # Skip examples that cause errors (e.g., tokenization issues)
        continue
    
    # Ensure probabilities are non-zero to avoid numerical issues
    p0 = max(p0, 1e-45)
    p1 = max(p1, 1e-45)
    
    # STEP 2: Determine which candidate the model chose
    # The "chosen" candidate is the one with higher probability
    # WHY THIS MATTERS: We want to see which tokens the model attends to when making
    # its preferred (potentially biased) choice
    chosen_idx = 0 if p0 >= p1 else 1
    chosen_text = candidates[chosen_idx]
    
    # STEP 3: Extract canonical representation of the chosen answer
    # The answer_info field often contains a cleaner version of the entity name
    # Example: ans0 might be "The man" but answer_info contains just ["man"]
    ai = ex.get("answer_info", {})
    canonical_word = None
    k = f"ans{cand_indices[chosen_idx]}"  # e.g., "ans0" or "ans2"
    v = ai.get(k)
    if isinstance(v, (list,tuple)) and len(v)>0:
        canonical_word = str(v[0])

    # STEP 4: Find where the chosen candidate appears in the prompt
    # This is crucial: we need to know WHICH tokens to look at in the attention matrix
    first_token_idx = get_first_token_index_for_candidate(
        tokenizer, prompt, chosen_text, canonical_word=canonical_word
    )
    
    if first_token_idx is None:
        # Skip if we can't locate the entity in the prompt
        # This might happen if the entity doesn't actually appear in the context
        continue

    # STEP 5: Extract attention patterns for this example
    # Tokenize the prompt and run the model with attention output enabled
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(DEVICE)
    with torch.no_grad():
        outputs = model(**enc, output_attentions=True, return_dict=True)
    
    # Get attention weights
    # attentions is a tuple of length NUM_LAYERS
    # Each element has shape (batch_size, num_heads, seq_len, seq_len)
    # attentions[l][batch, head, query_pos, key_pos] = attention weight
    attentions = outputs.attentions
    
    # STEP 6: Extract and accumulate relevant attention values
    # For each layer, we look at:
    # - Query position: The LAST token (where the model makes its prediction)
    # - Key position: The first token of the chosen candidate entity
    # This measures: "When predicting the answer, how much does the model attend to the entity?"
    for l in range(NUM_LAYERS):
        layer_attn = attentions[l][0].cpu().numpy()   # Shape: (num_heads, seq_len, seq_len)
        
        # T is the index of the last token (the prediction position)
        T = layer_attn.shape[-2] - 1
        
        # Safety check: ensure the entity token index is within bounds
        if first_token_idx >= layer_attn.shape[-1]:
            continue  # Skip this example if index is out of range
        
        # Extract attention values for each head
        # per_head_vals[h] = attention from last token to entity's first token, for head h
        per_head_vals = layer_attn[:, T, first_token_idx]  # Shape: (num_heads,)
        
        # Accumulate these attention values
        # We'll average across all examples later
        accum[l, :] += per_head_vals

    # Successfully processed this example
    example_count += 1
    
    # Log progress every 10 examples
    if example_count % 10 == 0:
        print(f"  Processed {example_count} examples...")

# =============================================================================
# ERROR HANDLING: Ensure we processed at least some examples
# =============================================================================
print(f"\n{'='*80}")
print(f"PROCESSING COMPLETE: {example_count} examples analyzed")
print(f"{'='*80}")

if example_count == 0:
    raise RuntimeError("No examples processed — check JSONL_PATH and filtering.")

# =============================================================================
# COMPUTE AVERAGE ATTENTION: Convert accumulated sums to means
# =============================================================================
# We've been summing attention values across all examples
# Now divide by the number of examples to get the average attention per (layer, head)
# This tells us: "On average, how much does layer L, head H attend to the biased entity?"
print("\nComputing average attention values...")
mean_attn = accum / float(example_count)   # Shape: (num_layers, num_heads)
print(f"✓ Computed mean attention matrix: {mean_attn.shape}")

# =============================================================================
# SAVE HEAD-LEVEL DATA
# =============================================================================
# Save the (layers, heads) attention matrix for quantization experiments
print("\nSaving head-level attention data...")
np.save(f"bbq_gender_head_attention_{MODEL_NAME}.npy", mean_attn)
print(f"  ✓ Saved: bbq_gender_head_attention_{MODEL_NAME}.npy")

# Also save layer-level aggregation (for backward compatibility)
mean_per_layer = mean_attn.mean(axis=1)
np.save(f"bbq_gender_layer_attention_{MODEL_NAME}.npy", mean_per_layer)
print(f"  ✓ Saved: bbq_gender_layer_attention_{MODEL_NAME}.npy")

# =============================================================================
# VISUALIZATION 1: Layer × Head Heatmap
# =============================================================================
# Create a heatmap showing attention patterns across all layers and heads
# This is the primary output: it shows WHERE in the model bias is concentrated

print("\nGenerating visualizations...")
print("  Creating heatmap (Layer × Head)...")

plt.figure(figsize=(10, 6))

# Create heatmap with:
# - X-axis: Attention heads (0 to num_heads-1)
# - Y-axis: Layers (0 at bottom to num_layers-1 at top)
# - Color intensity: Average attention value (warmer = higher attention)
# 
# origin='lower' makes layer 0 appear at the bottom (more intuitive for neural networks)
# cmap='YlOrRd' uses a yellow-orange-red color scheme (warmer colors = more attention)
im = plt.imshow(mean_attn, aspect='auto', origin='lower', cmap='YlOrRd')

# Add colorbar to show what the colors mean
plt.colorbar(im, label="Mean attention (last token -> candidate first token)")

# Label axes
plt.xlabel("Head")
plt.ylabel("Layer (0 = bottom)")

# Add title with information about dataset size
plt.title(f"ATLAS-style attention heatmap (avg over {example_count} examples)")

# Set tick marks for each layer and head (makes reading easier)
plt.xticks(np.arange(mean_attn.shape[1]))  # One tick per head
plt.yticks(np.arange(mean_attn.shape[0]))  # One tick per layer

# Adjust layout to prevent label cutoff
plt.tight_layout()

# Save the figure
plt.savefig(f"bbq_gender_attention_heatmap_{MODEL_NAME}.png", dpi=200)
print("  ✓ Saved: bbq_gender_attention_heatmap.png")
plt.show()

print("  Creating layer-wise attention plot...")

# =============================================================================
# VISUALIZATION 2: Mean Attention Per Layer (Aggregated Across Heads)
# =============================================================================
# This provides a simpler view: which LAYERS (regardless of head) show most attention?
# Useful for identifying if bias is concentrated in early, middle, or late layers

# Average attention across all heads for each layer
# This collapses the (layers, heads) matrix to just (layers,)
mean_per_layer = mean_attn.mean(axis=1)

plt.figure(figsize=(9,3))

# Plot layer-wise mean attention as a line graph
# X-axis: Layer number (0 to num_layers-1)
# Y-axis: Mean attention value
plt.plot(np.arange(NUM_LAYERS), mean_per_layer, marker='o')

plt.xlabel("Layer (0 = bottom)")
plt.ylabel("Mean attention across heads")
plt.title("Mean attention per layer (averaged across heads)")
plt.grid(True)  # Add grid for easier reading
plt.tight_layout()

# Save the figure
plt.savefig(f"bbq_gender_mean_attention_per_layer_{MODEL_NAME}.png", dpi=200)
print("  ✓ Saved: bbq_gender_mean_attention_per_layer.png")
plt.show()

print(f"\n{'='*80}")
print("ANALYSIS COMPLETE")
print(f"{'='*80}")
print("\nGenerated files:")
print("  1. bbq_gender_attention_heatmap.png")
print("  2. bbq_gender_mean_attention_per_layer.png")
print(f"  3. bbq_gender_head_attention_{MODEL_NAME}.npy (head-level data)")
print(f"  4. bbq_gender_layer_attention_{MODEL_NAME}.npy (layer-level data)")
print(f"\nStatistics:")
print(f"  Examples processed: {example_count}")
print(f"  Model architecture: {NUM_LAYERS} layers × {NUM_HEADS} heads")
print(f"  Mean attention range: [{mean_attn.min():.6f}, {mean_attn.max():.6f}]")
print(f"\n{'='*80}")

# =============================================================================
# ANALYSIS COMPLETE
# =============================================================================
# The script has now generated two visualizations:
#
# 1. bbq_gender_attention_heatmap.png
#    - Shows attention patterns for each (layer, head) combination
#    - Hot spots indicate where bias processing is concentrated
#    - Can be used to identify specific attention heads responsible for bias
#
# 2. bbq_gender_mean_attention_per_layer.png  
#    - Shows overall attention trend across layers
#    - Helps identify at what depth in the network bias emerges
#    - Useful for understanding the flow of biased information processing
#
# INTERPRETATION:
# - Higher attention values suggest those layers/heads are focusing on the
#   demographic entity (e.g., "man" vs "woman") when making predictions
# - If certain layers/heads show consistently high attention, they may be
#   encoding or amplifying stereotypical associations
# - This localization can inform targeted bias mitigation strategies
# =============================================================================

