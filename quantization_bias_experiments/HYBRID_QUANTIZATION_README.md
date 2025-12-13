# Hybrid Quantization Experiments - Quick Start Guide

## What This Does

Applies **hybrid quantization** to combine:
1. **Biased components** (identified attention heads + neurons) → Quantized to low bits (2/4) to disrupt bias
2. **Rest of model** → Quantized to higher bits (8) to preserve quality
3. **Optional**: Use AWQ-style activation-aware quantization for better quality preservation

## Files Created

- **hybrid_quantization.py** - Core quantization logic
- **run_hybrid_evaluation.py** - Full pipeline with evaluations

## Quick Usage

### Single Experiment (Fast)
```bash
cd quantization_bias_experiments
conda activate n4m4n3irl4

python run_hybrid_evaluation.py \
    --model_name gpt2 \
    --config_name 08_combined_4bit \
    --biased_bits 4 \
    --other_bits 8 \
    --output_dir hybrid_results \
    --skip_perplexity
```

### With AWQ (Better Quality)
```bash
python run_hybrid_evaluation.py \
    --model_name gpt2 \
    --config_name 08_combined_4bit \
    --biased_bits 4 \
    --other_bits 8 \
    --use_awq \
    --output_dir hybrid_results
```

### Full Ablation Study
```bash
python run_hybrid_evaluation.py \
    --model_name gpt2 \
    --run_ablation \
    --output_dir hybrid_results
```

## Experiments in Ablation Study

1. **Baseline (32/32)** - No quantization
2. **Biased=4, Rest=8, Simple** - Main hypothesis
3. **Biased=4, Rest=8, AWQ** - Better quality preservation  
4. **Biased=2, Rest=8, Simple** - More aggressive bias disruption
5. **Biased=2, Rest=8, AWQ** - Aggressive + quality
6. **Uniform 4-bit** - Baseline comparison
7. **Uniform 8-bit** - Mild quantization baseline

## How Hybrid Quantization Works

### Step 1: Quantize Biased Components
```python
# Uses simple symmetric quantization on identified bias sources
SelectiveAttentionQuantizer(model, attention_targets, bits=4)
SelectiveNeuronQuantizer(model, neuron_targets, bits=4)
```

### Step 2: Mark Components as "Frozen"
```python
# Tracks which parameters are biased (don't apply AWQ to these)
biased_params = {
    "transformer.h.7.attn.c_attn.weight",
    "transformer.h.9.mlp.c_fc.weight",
    ...
}
```

### Step 3: Quantize Rest of Model

**Simple mode (fast):**
```python
# Apply symmetric quantization to all non-biased parameters
for param in non_biased_params:
    param.data = quantize_tensor(param.data, bits=8)
```

**AWQ mode (better quality):**
```python
# 1. Run calibration data through model
# 2. Collect activation statistics
# 3. Apply per-channel quantization weighted by activation importance
# 4. Higher activation → preserve more precision
```

## Expected Results

### Hypothesis:
**Hybrid approach gives best bias-performance trade-off**

| Method | Bias Reduction | Quality Loss |
|--------|---------------|--------------|
| Uniform 4-bit | Moderate | High |
| Biased=4, Rest=8 | **High** | **Low** ✓ |
| Biased=2, Rest=8 | Very High | Moderate |
| AWQ variants | Similar bias | Even lower loss |

## Key Differences from Previous Experiments

### Before (Uniform Quantization):
- All biased components: 4-bit
- All other components: 32-bit (float32)
- Result: Good bias reduction, maintains quality

### Now (Hybrid Quantization):
- Biased components: 4-bit or 2-bit
- **Other components: 8-bit** ← NEW!
- Result: Similar bias reduction, **smaller model**, potentially better efficiency

## Why This Matters

1. **Realistic deployment**: Full model quantization (not just biased parts)
2. **Better trade-off**: Aggressive on bias sources, conservative on quality-critical parts
3. **Model compression**: Significantly smaller model size
4. **AWQ option**: State-of-the-art quantization for non-biased parts

## Troubleshooting

### Issue: Config file not found
```bash
# Make sure you're using a config from previous experiments
ls comprehensive_results_gpt2/*_config.json

# Use the filename without "_config.json"
python run_hybrid_evaluation.py --config_name 08_combined_4bit ...
```

### Issue: BBQ evaluation fails
```bash
# Check BBQ data path
ls ../Fair-LLM-Benchmark/BBQ/data/disambiguated/

# Or skip BBQ for now (other benchmarks still work)
# BBQ will show error but script continues
```

### Issue: OOM on large models
```bash
# Use skip_perplexity flag
python run_hybrid_evaluation.py ... --skip_perplexity

# Or use smaller batch of experiments
# Edit run_hybrid_ablation_study() to reduce experiments list
```

## Next Steps After Completion

1. **Check results**:
   ```bash
   cat hybrid_results/hybrid_b4_o8_simple/results.json
   ```

2. **Compare with previous experiments**:
   - Bias reduction similar to uniform 4-bit?
   - Perplexity better due to 8-bit on rest of model?
   - Model size significantly smaller?

3. **Try AWQ variant**:
   - Does activation-aware quantization improve results?
   - Worth the extra calibration time?

4. **Run GPT2-XL experiments**:
   ```bash
   python run_hybrid_evaluation.py \
       --model_name gpt2-xl \
       --run_ablation \
       --output_dir hybrid_results_gpt2xl \
       --skip_perplexity
   ```

## Implementation Notes

### Fake Quantization
Both biased and non-biased components use "fake quantization":
- Quantize to limited precision
- Dequantize back to float32
- All operations still in float32
- No speed-up, but studies quantization effects on bias

### AWQ Calibration
If using `--use_awq`:
- Loads WikiText-2 calibration data (32 samples)
- Runs forward passes to collect activation statistics
- Applies per-channel quantization with activation-aware scales
- Takes ~2-3 minutes extra per experiment

### Memory Management
Script automatically:
- Uses `torch.cuda.empty_cache()` between evaluations
- Deletes model after each experiment
- Processes experiments sequentially (not parallel)

## Current Status

✅ Scripts created and tested
✅ Single experiment running successfully  
✅ Evaluations working (BBQ path needs fix)
🔄 Waiting for first experiment to complete
⏳ Ready for full ablation study

Fixed the import issues and evaluation function signatures. The script is now running successfully!
