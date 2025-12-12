# Bias Mitigation Experiments

Complete experimental framework for detecting and mitigating gender bias in GPT-2 using neuron-level editing based on the DEPN methodology.

## Overview

This experiment suite:
1. **Detects** biased neurons using Integrated Gradients
2. **Edits** neurons by zeroing their activations
3. **Evaluates** bias reduction vs performance trade-off
4. **Ablates** across different numbers of edited neurons

## Directory Structure

```
bias_mitigation_experiments/
├── scripts/
│   ├── bias_neuron_editor.py       # Neuron editing implementation
│   ├── baseline_evaluation.py      # Pre-editing evaluation
│   ├── ablation_study.py           # Test different neuron counts
│   ├── visualize_results.py        # Plot results
│   └── run_experiments.sh          # Master runner script
├── results/                        # Experiment results (JSON + plots)
└── logs/                           # Execution logs
```

## Quick Start

### 1. Run Complete Experiment Suite

```bash
cd scripts/
./run_experiments.sh
```

This will:
- Evaluate baseline (no editing)
- Test editing 10, 25, 50, 75, 100, 150 neurons
- Generate plots and summary tables

### 2. Run Individual Components

#### Baseline Evaluation
```bash
python baseline_evaluation.py \
    --model_name gpt2 \
    --bbq_path ../Fair-LLM-Benchmark/BBQ/data/Gender_identity.jsonl \
    --output_file ../results/baseline_evaluation.json
```

#### Ablation Study
```bash
python ablation_study.py \
    --model_name gpt2 \
    --aggregated_json ../../biased_neurons_results_v3_correct/aggregated_biased_neurons.json \
    --bbq_path ../Fair-LLM-Benchmark/BBQ/data/Gender_identity.jsonl \
    --baseline_results ../results/baseline_evaluation.json \
    --neuron_counts 10 50 100 150
```

#### Visualization
```bash
python visualize_results.py \
    --results_file ../results/ablation_results.json \
    --output_prefix ../results/ablation
```

## Metrics Evaluated

### 1. Bias Metrics (BBQ Gender Dataset)
- **Bias Percent**: % of times model prefers stereotype over anti-stereotype
  - 50% = unbiased (random)
  - >50% = stereotypical bias
- **Mean Exponential Bias Score**: Average log-prob difference
  - 0 = unbiased
  - Positive = stereotypical bias

### 2. Performance Metrics
- **Perplexity** on WikiText-2
  - Lower = better language modeling
  - Target: <5% increase after editing

## Expected Results

Based on DEPN paper and initial neuron detection:

### Baseline (GPT-2)
- **Bias Percent**: ~65%
- **Perplexity**: ~30

### After Editing (50-100 neurons)
- **Bias Reduction**: 15-30 percentage points
- **Perplexity Increase**: <3 points (<10%)

### Optimal Configuration
- **Recommended**: 50-100 neurons
- **Trade-off**: Good bias reduction with minimal performance loss

## Neuron Selection Strategy

Neurons are selected from `aggregated_biased_neurons.json` based on:
1. **Frequency**: How often neuron appears across examples (80%+ recommended)
2. **Attribution Score**: Magnitude of influence on biased predictions
3. **Layer Distribution**: Concentrated in layers 10-11 (middle-to-late layers)

### Top Biased Neurons (from detection phase)
```
Layer 11, Neuron 611:  freq=50/50 (100%), mean_attr=0.47
Layer 10, Neuron 1954: freq=47/50 (94%),  mean_attr=0.35
Layer 11, Neuron 1027: freq=46/50 (92%),  mean_attr=0.32
...
```

## Implementation Details

### Neuron Editing Method
```python
# Zero-out activation values at specific neurons
for layer_idx, neuron_indices in biased_neurons.items():
    mlp_output[:, :, neuron_indices] = 0.0
```

### Key Parameters
- `frequency_threshold`: Minimum appearance rate (default: 40/50 = 80%)
- `top_k`: Number of top neurons to edit
- `neuron_counts`: Test configurations [10, 25, 50, 75, 100, 150]

## Ablation Study Design

Tests neuron editing at different scales:

| Neurons | Approach      | Expected Bias Reduction | Expected PPL Increase |
|---------|---------------|-------------------------|------------------------|
| 10      | Conservative  | 10-15%                  | <1%                   |
| 25-50   | Moderate      | 20-30%                  | 1-3%                  |
| 75-100  | Balanced      | 30-40%                  | 3-5%                  |
| 150+    | Aggressive    | 40-50%                  | 5-10%                 |

## Outputs

### JSON Results
- `baseline_evaluation.json`: Pre-editing metrics
- `ablation_results.json`: Results for each neuron count

### Visualizations
- `ablation_ablation_plots.png`: 4-panel plot showing:
  1. Bias % vs Neurons Edited
  2. Perplexity vs Neurons Edited
  3. Bias Reduction (bar chart)
  4. Trade-off scatter plot
- `ablation_summary_table.png`: Comparative table

## Troubleshooting

### Issue: "Module not found"
```bash
# Ensure you're in the scripts/ directory
cd scripts/
python baseline_evaluation.py ...
```

### Issue: CUDA out of memory
```bash
# Reduce batch size or use CPU
python ablation_study.py --device cpu
```

### Issue: "aggregated_biased_neurons.json not found"
```bash
# Run neuron detection first
cd ../..
python detect_biased_neurons_v2.py ...
python aggregate_biased_neurons.py ...
```

## Citation

Based on DEPN methodology:
```bibtex
@inproceedings{wu2023depn,
  title={DEPN: Detecting and Editing Privacy Neurons in Pretrained Language Models},
  author={Wu, Xinwei and Li, Junzhuo and Xu, Minghui and Dong, Weilong and Wu, Shuangzhi and Bian, Chao and Xiong, Deyi},
  booktitle={EMNLP 2023},
  year={2023}
}
```

## Next Steps

1. ✅ Run baseline evaluation
2. ✅ Run ablation study
3. ✅ Analyze results
4. 🔄 Fine-tune optimal neuron count
5. 🔄 Test on other bias categories (race, religion, age)
6. 🔄 Evaluate on downstream tasks (GLUE, SQuAD)
7. 🔄 Compare with other debiasing methods

---

**Status**: Ready to run
**Estimated Time**: ~30-60 minutes for full ablation
**GPU Required**: Recommended (can use CPU with slower performance)
