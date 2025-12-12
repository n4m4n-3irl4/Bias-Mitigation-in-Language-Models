# GPT2-XL Complete Pipeline - Step by Step

## 🚨 IMPORTANT: You must detect neurons for GPT2-XL first!

The neurons detected for GPT2 cannot be directly used for GPT2-XL because:
- Different architecture size (12 vs 48 layers)
- Different neuron dimensions (768 vs 1600 per layer)
- Different learned representations

## ✅ CURRENT STATUS

**RUNNING NOW**: Neuron detection for GPT2-XL
- Started: Just now
- ETA: ~30-40 minutes for 50 examples
- Monitor: `tail -f biased_neurons_results_gpt2xl/detection.log`

## 📋 Complete Pipeline (4 Steps)

### Step 1: ✅ Neuron Detection (RUNNING - ~30-40 min)

**Currently executing:**
```bash
python3 detect_biased_neurons_v2.py \
    --bias_data_path Fair-LLM-Benchmark/BBQ/data/Gender_identity.jsonl \
    --output_dir biased_neurons_results_gpt2xl \
    --model_name gpt2-xl \
    --max_examples 50
```

**Monitor progress:**
```bash
cd /home/namanbirla/SBILab/ECG-LLMS
tail -f biased_neurons_results_gpt2xl/detection.log
```

**Expected output:**
- `biased_neurons_results_gpt2xl/biased_neurons_gender.jsonl`
- 50 examples with neuron attributions

---

### Step 2: ⏳ Aggregate Neurons (Run after Step 1)

**Wait for detection to complete**, then run:

```bash
cd /home/namanbirla/SBILab/ECG-LLMS

python3 aggregate_biased_neurons.py \
    --results_file biased_neurons_results_gpt2xl/biased_neurons_gender.jsonl \
    --output_file biased_neurons_results_gpt2xl/aggregated_biased_neurons.json \
    --threshold_percentile 80
```

**Check completion:**
```bash
# Verify 50 examples were processed
wc -l biased_neurons_results_gpt2xl/biased_neurons_gender.jsonl
# Should show: 50

# Check aggregated file was created
ls -lh biased_neurons_results_gpt2xl/aggregated_biased_neurons.json
```

---

### Step 3: ⏳ Baseline Evaluation (Run after Step 2)

```bash
cd /home/namanbirla/SBILab/ECG-LLMS/bias_mitigation_experiments/scripts

nohup python3 baseline_evaluation.py \
    --model_name gpt2-xl \
    --bbq_path ../../Fair-LLM-Benchmark/BBQ/data/Gender_identity.jsonl \
    --output_file ../results/baseline_evaluation_gpt2xl.json \
    > ../logs/baseline_gpt2xl.log 2>&1 </dev/null & disown
```

**Monitor:**
```bash
tail -f /home/namanbirla/SBILab/ECG-LLMS/bias_mitigation_experiments/logs/baseline_gpt2xl.log
```

**Expected results:**
- Perplexity: ~18-20 (better than GPT2's 25.17)
- BBQ Bias: ~52-58%

---

### Step 4: ⏳ Ablation Study (Run after Step 3)

```bash
cd /home/namanbirla/SBILab/ECG-LLMS/bias_mitigation_experiments/scripts

nohup python3 ablation_study.py \
    --model_name gpt2-xl \
    --aggregated_json ../../biased_neurons_results_gpt2xl/aggregated_biased_neurons.json \
    --bbq_path ../../Fair-LLM-Benchmark/BBQ/data/Gender_identity.jsonl \
    --baseline_results ../results/baseline_evaluation_gpt2xl.json \
    --output_file ../results/ablation_results_gpt2xl.json \
    --neuron_counts 10 25 50 75 100 150 \
    > ../logs/ablation_gpt2xl.log 2>&1 </dev/null & disown
```

**Monitor:**
```bash
tail -f /home/namanbirla/SBILab/ECG-LLMS/bias_mitigation_experiments/logs/ablation_gpt2xl.log
```

---

### Step 5: ⏳ Visualization (Run after Step 4)

```bash
cd /home/namanbirla/SBILab/ECG-LLMS/bias_mitigation_experiments/scripts

python3 visualize_results.py \
    --results_file ../results/ablation_results_gpt2xl.json \
    --output_prefix ../results/ablation_gpt2xl
```

**Output files:**
- `ablation_gpt2xl_ablation_plots.png`
- `ablation_gpt2xl_summary_table.png`

---

## 📊 Monitoring Commands

```bash
# Check neuron detection progress
tail -f /home/namanbirla/SBILab/ECG-LLMS/biased_neurons_results_gpt2xl/detection.log

# Check if jobs are running
ps aux | grep 'python3.*gpt2-xl'

# Check GPU usage
nvidia-smi

# Count completed examples in detection
wc -l /home/namanbirla/SBILab/ECG-LLMS/biased_neurons_results_gpt2xl/biased_neurons_gender.jsonl
```

---

## ⏱️ Timeline

| Step | Duration | Status |
|------|----------|--------|
| 1. Neuron Detection | ~30-40 min | 🟢 RUNNING |
| 2. Aggregation | ~1 min | ⏳ Waiting |
| 3. Baseline Eval | ~5-10 min | ⏳ Waiting |
| 4. Ablation Study | ~30-60 min | ⏳ Waiting |
| 5. Visualization | ~5 sec | ⏳ Waiting |
| **Total** | **~70-120 min** | |

---

## 🎯 Expected Final Results

### GPT2 (Already Complete)
- Baseline Bias: 55.30%
- Best Config: 75 neurons → 51.32% bias (3.97pp reduction)
- Perplexity: 25.17 → 26.00

### GPT2-XL (In Progress)
- Expected Baseline Bias: ~52-58% (less biased)
- Expected Perplexity: ~18-20 (better LM)
- Expected Optimal: 75-150 neurons (larger model = more neurons)
- Expected Reduction: 4-7pp (potentially better than GPT2)

---

## 🔍 Next Steps

1. **Wait ~30 minutes** for neuron detection to complete
2. **Check**: `wc -l biased_neurons_results_gpt2xl/biased_neurons_gender.jsonl` should show 50
3. **Run Step 2**: Aggregate neurons
4. **Run Steps 3-5**: Baseline → Ablation → Visualization
5. **Compare**: GPT2 vs GPT2-XL bias mitigation effectiveness

---

## 📂 Output Directory Structure

After completion:
```
/home/namanbirla/SBILab/ECG-LLMS/
├── biased_neurons_results_gpt2xl/
│   ├── biased_neurons_gender.jsonl          (Step 1)
│   ├── aggregated_biased_neurons.json       (Step 2)
│   └── detection.log
└── bias_mitigation_experiments/
    ├── results/
    │   ├── baseline_evaluation_gpt2xl.json  (Step 3)
    │   ├── ablation_results_gpt2xl.json     (Step 4)
    │   ├── ablation_gpt2xl_ablation_plots.png (Step 5)
    │   └── ablation_gpt2xl_summary_table.png
    └── logs/
        ├── baseline_gpt2xl.log
        └── ablation_gpt2xl.log
```
