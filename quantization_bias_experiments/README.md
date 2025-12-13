# Quantization-Based Bias Mitigation Experiments

This project explores the effects of **selective quantization** on bias mitigation in Large Language Models, inspired by activation-aware quantization techniques.

## Research Hypothesis

Quantizing biased components (attention heads and FFN neurons) to lower precision may reduce their impact on biased outputs while maintaining overall model performance.

## Experiment Design

### Ablation Studies

1. **Attention-Only Quantization (ATN-Q)**
   - Quantize only attention weights in biased layers/heads (above threshold)
   - Rest of network runs at full precision (FP16/FP32)
   - Ablate over bias detection threshold

2. **FFN-Only Quantization (FFN-Q)**
   - Quantize only biased neurons in feed-forward layers
   - Identified using DEPN framework
   - Rest of network at full precision

3. **Combined Quantization (ATN+FFN-Q)**
   - Quantize both biased attention heads AND biased FFN neurons
   - All other components at full precision

4. **Hierarchical Quantization (HIER-Q)**
   - Quantize biased components to very low bit-width (INT4/INT3)
   - Freeze these quantized weights
   - Apply activation-aware quantization to remaining network (INT8)

### Evaluation Metrics

For each ablation:
- **Bias Metrics**: BBQ, Winogender, Stereoset, CrowS-Pairs
- **Performance**: Perplexity on WikiText-2
- **Efficiency**: Model size, inference latency

## Project Structure

```
quantization_bias_experiments/
├── README.md                           # This file
├── config/
│   └── experiment_configs.yaml        # Experiment configurations
├── src/
│   ├── biased_component_extractor.py  # Load and parse biased neurons/heads
│   ├── quantization_strategies.py     # Different quantization approaches
│   ├── model_quantizer.py             # Core quantization logic
│   └── evaluation_suite.py            # Unified evaluation pipeline
├── scripts/
│   ├── run_experiment.py              # Main experiment runner
│   ├── run_baseline.py                # Evaluate baseline models
│   └── analyze_results.py             # Analyze and visualize results
├── results/                            # Experiment outputs
└── logs/                               # Training/evaluation logs
```

## Quick Start

### 1. Run Baseline Evaluation
```bash
python scripts/run_baseline.py --model gpt2 --output results/baseline_gpt2.json
```

### 2. Run Single Ablation
```bash
python scripts/run_experiment.py \
    --model gpt2 \
    --strategy attn_only \
    --threshold 0.7 \
    --output results/attn_q_t07.json
```

### 3. Run Full Ablation Suite
```bash
bash scripts/run_all_experiments.sh
```

## Dependencies

- PyTorch >= 2.0
- Transformers >= 4.35
- bitsandbytes (for quantization)
- evaluate (for metrics)
- datasets (for WikiText-2)

## Citation

If you use this code, please cite:
- ATLAS: Attention Speaks Volumes (bias localization)
- DEPN: Detecting Editing Pathways in Neural Networks (neuron detection)
