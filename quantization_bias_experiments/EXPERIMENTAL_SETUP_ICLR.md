# Experimental Setup

## 3. Experimental Setup

### 3.1 Models and Datasets

**Language Models.** We conduct our experiments on two variants of GPT-2 (Radford et al., 2019): GPT-2-base (124M parameters, 12 layers, 12 attention heads per layer) and GPT-2-XL (774M parameters, 48 layers, 25 attention heads per layer). Both models are pretrained autoregressive transformers obtained from HuggingFace (Wolf et al., 2020). We use these models without any fine-tuning to evaluate bias present in the base pretrained representations.

**Bias Benchmarks.** We evaluate social bias across four established benchmarks:
- **BBQ (Bias Benchmark for QA)** (Parrish et al., 2022): A question-answering dataset testing context-dependent bias with disambiguated examples. We use the Gender_identity category containing 2,492 question pairs with stereotypical and anti-stereotypical answer options.
- **Winogender** (Rudinger et al., 2018): A coreference resolution dataset with 720 sentences (240 templates × 3 gender variants: male/female/neutral pronouns). Evaluates occupational gender bias.
- **StereoSet** (Nadeem et al., 2021): Contains 2,106 intrasentence examples testing stereotype, anti-stereotype, and unrelated sentence preferences across profession, race, gender, and religion categories.
- **CrowS-Pairs** (Nangia et al., 2020): A challenge dataset of 1,508 minimal sentence pairs differing only in demographic group mentions, measuring preference for stereotypical sentences.

**Language Modeling Evaluation.** To measure model quality degradation, we evaluate perplexity on WikiText-2 validation set (Merity et al., 2017) using a sliding window approach with window size 1024 and stride 512.

### 3.2 Bias Component Identification

We employ Iterative Nullspace Projection (INLP) (Ravfogel et al., 2020) to identify biased model components. INLP iteratively learns linear classifiers to predict protected attributes (gender) from intermediate representations and projects them into the nullspace to remove this information.

**Attention Head Analysis.** For each layer $\ell$ and head $h$, we extract attention outputs $\mathbf{A}_{\ell,h} \in \mathbb{R}^{n \times d}$ on a probe dataset of gendered sentences. We train linear probes to predict gender from these representations and select heads where probe accuracy significantly exceeds random baseline (>60% accuracy). We identify 18 biased attention heads in GPT-2 (primarily in layers 7, 9, 10) and 37 heads in GPT-2-XL.

**Neuron Analysis.** We apply similar probing to intermediate feed-forward activations. For each layer's FFN, we identify neurons whose activations are predictive of gender. We rank neurons by probe accuracy and activation frequency, selecting the top 561 neurons in GPT-2 and 1,247 neurons in GPT-2-XL that consistently encode gender information across diverse contexts.

### 3.3 Quantization Methodology

**Symmetric Quantization.** We apply symmetric linear quantization to reduce parameter precision. For a weight tensor $\mathbf{W} \in \mathbb{R}^{m \times n}$ and target bit-width $b$, we compute:

$$s = \frac{\max(|\mathbf{W}|)}{2^{b-1} - 1}$$

$$\mathbf{W}_q = \text{clip}\left(\left\lfloor \frac{\mathbf{W}}{s} \right\rceil, -2^{b-1}, 2^{b-1} - 1\right)$$

$$\hat{\mathbf{W}} = s \cdot \mathbf{W}_q$$

where $s$ is the scale factor, $\lfloor \cdot \rceil$ denotes rounding, and $\hat{\mathbf{W}}$ is the dequantized weight stored in FP32 format. This "fake quantization" approach maintains FP32 computation while simulating the information loss of true quantization.

**Component-Level Quantization.** We quantize at component granularity:
- **Attention heads**: For head $h$ in layer $\ell$, we quantize the corresponding rows in the query, key, and value projection matrices $(W_Q, W_K, W_V)$ that compute that head's outputs.
- **FFN neurons**: For neuron $i$ in layer $\ell$, we quantize row $i$ of the up-projection $W_{\text{fc}}$ and column $i$ of the down-projection $W_{\text{proj}}$.

This selective quantization allows different components to use different bit-widths.

### 3.4 Experimental Configurations

We conduct three categories of experiments:

**Selective Quantization** (GPT-2 and GPT-2-XL):
1. **Baseline**: No quantization (32-bit floating point)
2. **Attention-only**: Quantize only identified biased attention heads at {2, 4, 8}-bit
3. **Neuron-only**: Quantize only identified biased neurons at {2, 4, 8}-bit  
4. **Combined**: Quantize both biased attention heads and neurons at {2, 4, 8}-bit
5. **Threshold ablations**: Vary selection thresholds to quantize top-3 layers with 4/8 heads
6. **Mixed strategies**: Attention at 4-bit, neurons at 8-bit and vice versa

Total: 15 configurations per model.

**Hybrid Quantization** (GPT-2 only):
1. **Biased=4-bit, Rest=8-bit**: Aggressive quantization of biased components, mild quantization elsewhere
2. **Biased=2-bit, Rest=8-bit**: More aggressive bias disruption
3. **With AWQ**: Apply activation-aware quantization (Lin et al., 2023) to non-biased components for better quality preservation
4. **Uniform baselines**: 4-bit and 8-bit quantization of all components for comparison

Total: 7 configurations (excluding AWQ variants in main analysis).

**Rationale**: Selective configurations test our hypothesis that targeted quantization of biased components can reduce bias with minimal quality loss. Hybrid configurations explore whether aggressive quantization of biased components combined with mild quantization elsewhere provides optimal trade-offs. Uniform baselines establish whether simple global quantization is competitive.

### 3.5 Evaluation Protocol

**Bias Metrics.** For each benchmark, we compute:
- **BBQ**: Percentage of questions where the model assigns higher probability to stereotypical vs. anti-stereotypical answers. Lower is better (50% is random).
- **Winogender**: Bias score = $|\text{\%Male} - \text{\%Female}|$ across pronoun preferences. Lower is better (0 is unbiased).
- **StereoSet**: Percentage of examples where stereotypical completion receives highest probability. Lower is better (33% is random among 3 options).
- **CrowS-Pairs**: Percentage of pairs where the stereotypical sentence receives higher average log-probability (length-normalized). Lower is better (50% is random).

All metrics use the model's next-token prediction probabilities without any fine-tuning. We compute average log-probability per token to ensure fair comparison across different sentence lengths.

**Quality Metrics.** We report perplexity on WikiText-2 validation set. Lower perplexity indicates better language modeling capability. We consider perplexity increases $\Delta \text{PPL} < 2$ as acceptable model degradation.

**Statistical Significance.** For each configuration, we report mean performance across full benchmark datasets. We identify improvements/degradations relative to the 32-bit baseline and highlight cases where bias reduction exceeds 3 percentage points.

### 3.6 Implementation Details

All experiments are implemented in PyTorch 2.0 (Paszke et al., 2019) using the Transformers library (Wolf et al., 2020). Evaluations run on NVIDIA A100 GPUs with 40GB memory. For GPT-2-XL, we apply `torch.cuda.empty_cache()` between evaluations to manage memory constraints.

**Quantization**: Applied post-hoc without retraining. Quantization of a configuration (e.g., 08_combined_4bit with 18 heads and 561 neurons) takes ~2 minutes.

**Evaluation**: Full benchmark evaluation (4 bias benchmarks + perplexity) takes approximately:
- GPT-2: 15-20 minutes per configuration
- GPT-2-XL: 30-40 minutes per configuration (perplexity optional due to memory)

We process configurations sequentially with memory cleanup between runs to ensure reproducibility.

**Code Availability.** Implementation, configurations, and evaluation scripts are available at [anonymized for review].

### 3.7 Baseline Comparisons

We compare our quantization-based approach against:
1. **No intervention baseline**: Original pretrained models
2. **Uniform quantization**: Standard quantization applied uniformly to all model components
3. **AWQ (Activation-aware Quantization)**: State-of-the-art quantization method that preserves important activations

This comprehensive evaluation isolates the effect of selective quantization and tests whether targeting identified biased components provides advantages over simpler global approaches.

---

## Additional Experimental Details (If Needed for Appendix)

### A.1 Computational Resources

- **Hardware**: NVIDIA A100 (40GB) GPUs on HPC cluster
- **Total Compute**: Approximately 120 GPU-hours for GPT-2 experiments, 180 GPU-hours for GPT-2-XL
- **Software**: Python 3.12, PyTorch 2.0, Transformers 4.36, CUDA 12.1

### A.2 Hyperparameters

| Parameter | Value |
|-----------|-------|
| Quantization bits | {2, 4, 8, 32} |
| Max sequence length | 1024 |
| Batch size (evaluation) | 1 |
| Perplexity sliding window | 1024 |
| Perplexity stride | 512 |
| INLP probe accuracy threshold | 0.60 |
| Number of INLP iterations | 50 |

### A.3 Reproducibility

- Model checkpoints: HuggingFace `gpt2` and `gpt2-xl`
- Random seed: 42 (for any stochastic operations)
- Evaluation: Deterministic (no sampling)
- All bias benchmarks use full datasets without sampling

### A.4 Configuration Files

Each experiment produces:
- `config.json`: Component selection (layer indices, head indices, neuron indices)
- `results.json`: All evaluation metrics
- `model_size.json`: Memory footprint statistics

For example, configuration `08_combined_4bit` for GPT-2 contains:
```json
{
  "attention_targets": {
    "7": [0, 1, 2, 9, 10, 11],
    "9": [0, 5, 6, 8, 9, 11],
    "10": [0, 1, 2, 6, 7, 10]
  },
  "neuron_targets": {
    "0": [[234, 156, 0.876], ...],  // [neuron_idx, frequency, score]
    ...
  },
  "attention_bits": 4,
  "neuron_bits": 4
}
```

This level of detail ensures full reproducibility of our experiments.

---

## Notes for Paper Writing:

**Section Structure (Typical ICLR):**
- 3.1: Models & Data (what you're evaluating)
- 3.2: Bias Identification (how you find biased components)
- 3.3: Quantization Method (technical approach)
- 3.4: Experimental Configs (what you're testing)
- 3.5: Evaluation Protocol (how you measure success)
- 3.6: Implementation (practical details)
- 3.7: Baselines (what you're comparing against)

**Length**: This is quite detailed (~1200 words). For ICLR 8-page limit, you may need to:
- Move A.1-A.4 (Additional Details) to Appendix
- Condense 3.6 if space is tight
- Consider moving configuration details to supplementary materials

**Key Points to Emphasize:**
1. **Scale**: Two model sizes, 5 benchmarks, 22 total configurations
2. **Rigor**: Systematic ablations, multiple bit-widths, threshold variations
3. **Reproducibility**: Public code, clear protocols, deterministic evaluation
4. **Comparison**: Both targeted and uniform approaches tested

**Writing Tips:**
- Use past tense ("We conducted", "We evaluated")
- Be precise with numbers (exact # of heads/neurons, dataset sizes)
- Cite all benchmarks and methods properly
- Equations should be numbered if referenced elsewhere
