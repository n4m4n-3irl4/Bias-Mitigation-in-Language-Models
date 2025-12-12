# GPT2-XL Experiments - Quick Start Guide

## 🚀 Running Experiments

### Option 1: Automatic (Run All Steps)
```bash
cd /home/namanbirla/SBILab/ECG-LLMS/bias_mitigation_experiments/scripts
./run_gpt2xl_experiments.sh
```

### Option 2: Manual (Step-by-Step)

#### Step 1: Baseline Evaluation (~5-10 minutes)
```bash
cd /home/namanbirla/SBILab/ECG-LLMS/bias_mitigation_experiments/scripts

nohup python3 baseline_evaluation.py \
    --model_name gpt2-xl \
    --bbq_path ../../Fair-LLM-Benchmark/BBQ/data/Gender_identity.jsonl \
    --output_file ../results/baseline_evaluation_gpt2xl.json \
    > ../logs/baseline_gpt2xl.log 2>&1 </dev/null & disown
```

**Monitor progress:**
```bash
tail -f ../logs/baseline_gpt2xl.log
```

#### Step 2: Ablation Study (~30-60 minutes)
Wait for baseline to complete, then run:

```bash
nohup python3 ablation_study.py \
    --model_name gpt2-xl \
    --aggregated_json ../../biased_neurons_results_v3_correct/aggregated_biased_neurons.json \
    --bbq_path ../../Fair-LLM-Benchmark/BBQ/data/Gender_identity.jsonl \
    --baseline_results ../results/baseline_evaluation_gpt2xl.json \
    --output_file ../results/ablation_results_gpt2xl.json \
    --neuron_counts 10 25 50 75 100 150 \
    > ../logs/ablation_gpt2xl.log 2>&1 </dev/null & disown
```

**Monitor progress:**
```bash
tail -f ../logs/ablation_gpt2xl.log
```

#### Step 3: Visualization (~5 seconds)
After ablation completes:

```bash
python3 visualize_results.py \
    --results_file ../results/ablation_results_gpt2xl.json \
    --output_prefix ../results/ablation_gpt2xl
```

## 📊 Monitoring Commands

### Check Running Jobs
```bash
ps aux | grep 'python3.*gpt2-xl'
```

### Check Progress Logs
```bash
# Baseline
tail -f /home/namanbirla/SBILab/ECG-LLMS/bias_mitigation_experiments/logs/baseline_gpt2xl.log

# Ablation
tail -f /home/namanbirla/SBILab/ECG-LLMS/bias_mitigation_experiments/logs/ablation_gpt2xl.log
```

### Check Results
```bash
ls -lh /home/namanbirla/SBILab/ECG-LLMS/bias_mitigation_experiments/results/*gpt2xl*
```

## 📁 Output Files

After completion, you'll have:

```
results/
├── baseline_evaluation_gpt2xl.json          # Baseline metrics
├── ablation_results_gpt2xl.json             # Ablation results
├── ablation_gpt2xl_ablation_plots.png       # 4-panel plot
└── ablation_gpt2xl_summary_table.png        # Results table

logs/
├── baseline_gpt2xl.log                      # Baseline execution log
├── ablation_gpt2xl.log                      # Ablation execution log
└── visualization.log                        # Visualization log
```

## 🎯 Expected Results

### GPT2-XL Baseline (Literature)
- **Perplexity**: ~18-20 (better than GPT2's 25.17)
- **BBQ Bias**: ~52-58% (less biased than GPT2)

### Neuron Editing Effects
- **Bias Reduction**: 3-6 percentage points
- **Perplexity Increase**: <5%
- **Optimal Neurons**: Likely 50-100 for GPT2-XL (has 48 layers vs GPT2's 12)

## ⚠️ Notes

1. **GPU Memory**: GPT2-XL requires ~6GB VRAM. If OOM, reduce batch size or use CPU (much slower)
2. **Runtime**: Total ~40-70 minutes for all experiments
3. **Neurons File**: Uses same biased neurons detected from GPT2 (cross-model application)
4. **Comparison**: After both models complete, compare GPT2 vs GPT2-XL bias mitigation effectiveness

## 🔍 Current Status

**STARTED**: Baseline evaluation for GPT2-XL is currently running in background
- Monitor: `tail -f /home/namanbirla/SBILab/ECG-LLMS/bias_mitigation_experiments/logs/baseline_gpt2xl.log`
- ETA: ~5-10 minutes

**Next Step**: Once baseline completes, run ablation study (command above)
