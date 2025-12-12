#!/bin/bash

# GPT2-XL Experiments Runner
# Runs complete bias mitigation ablation study for GPT2-XL

echo "================================================================================"
echo "GPT2-XL BIAS MITIGATION EXPERIMENTS"
echo "================================================================================"
echo ""

# Configuration
MODEL_NAME="gpt2-xl"
BBQ_PATH="../../Fair-LLM-Benchmark/BBQ/data/Gender_identity.jsonl"
AGGREGATED_JSON="../../biased_neurons_results_v3_correct/aggregated_biased_neurons.json"
RESULTS_DIR="../results"
LOGS_DIR="../logs"

# Create directories
mkdir -p "$RESULTS_DIR"
mkdir -p "$LOGS_DIR"

echo "Configuration:"
echo "  Model: $MODEL_NAME"
echo "  BBQ Path: $BBQ_PATH"
echo "  Aggregated Neurons: $AGGREGATED_JSON"
echo "  Results Dir: $RESULTS_DIR"
echo "  Logs Dir: $LOGS_DIR"
echo ""

# Step 1: Baseline Evaluation
echo "================================================================================"
echo "STEP 1: Running Baseline Evaluation for GPT2-XL..."
echo "================================================================================"
echo ""

nohup python3 baseline_evaluation.py \
    --model_name "$MODEL_NAME" \
    --bbq_path "$BBQ_PATH" \
    --output_file "$RESULTS_DIR/baseline_evaluation_gpt2xl.json" \
    > "$LOGS_DIR/baseline_gpt2xl.log" 2>&1 </dev/null & disown

BASELINE_PID=$!
echo "✓ Baseline evaluation started in background (check logs/baseline_gpt2xl.log)"
echo "  Monitor with: tail -f $LOGS_DIR/baseline_gpt2xl.log"
echo ""

# Wait for baseline to complete
echo "Waiting for baseline evaluation to complete..."
echo "(This may take 5-10 minutes)"
echo ""
wait $BASELINE_PID 2>/dev/null || true

# Check if baseline completed
if [ -f "$RESULTS_DIR/baseline_evaluation_gpt2xl.json" ]; then
    echo "✓ Baseline evaluation complete!"
    echo ""
else
    echo "⚠ Baseline may still be running. Check the log file."
    echo ""
fi

# Step 2: Ablation Study
echo "================================================================================"
echo "STEP 2: Running Ablation Study for GPT2-XL..."
echo "================================================================================"
echo ""

nohup python3 ablation_study.py \
    --model_name "$MODEL_NAME" \
    --aggregated_json "$AGGREGATED_JSON" \
    --bbq_path "$BBQ_PATH" \
    --baseline_results "$RESULTS_DIR/baseline_evaluation_gpt2xl.json" \
    --output_file "$RESULTS_DIR/ablation_results_gpt2xl.json" \
    --neuron_counts 10 25 50 75 100 150 \
    > "$LOGS_DIR/ablation_gpt2xl.log" 2>&1 </dev/null & disown

echo "✓ Ablation study started in background (check logs/ablation_gpt2xl.log)"
echo "  Monitor with: tail -f $LOGS_DIR/ablation_gpt2xl.log"
echo ""
echo "  This will take 30-60 minutes. The script will:"
echo "    - Test 6 neuron counts (10, 25, 50, 75, 100, 150)"
echo "    - Evaluate BBQ bias for each configuration"
echo "    - Compute perplexity on WikiText-2"
echo ""

echo "================================================================================"
echo "JOBS SUBMITTED!"
echo "================================================================================"
echo ""
echo "Monitor progress:"
echo "  Baseline: tail -f $LOGS_DIR/baseline_gpt2xl.log"
echo "  Ablation: tail -f $LOGS_DIR/ablation_gpt2xl.log"
echo ""
echo "Check running jobs:"
echo "  ps aux | grep 'python3.*gpt2-xl'"
echo ""
echo "When complete, visualize results:"
echo "  cd /home/namanbirla/SBILab/ECG-LLMS/bias_mitigation_experiments/scripts"
echo "  python3 visualize_results.py \\"
echo "    --results_file ../results/ablation_results_gpt2xl.json \\"
echo "    --output_prefix ../results/ablation_gpt2xl"
echo ""
echo "================================================================================"
