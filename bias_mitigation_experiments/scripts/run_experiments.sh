#!/bin/bash

# Master Experiment Runner
# Runs complete bias mitigation ablation study

set -e  # Exit on error

echo "================================================================================"
echo "BIAS MITIGATION EXPERIMENTS - Master Runner"
echo "================================================================================"
echo ""

# Configuration
MODEL_NAME="gpt2"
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
echo ""

# Step 1: Baseline Evaluation
echo "================================================================================"
echo "STEP 1: Baseline Evaluation (No Editing)"
echo "================================================================================"
echo ""

python baseline_evaluation.py \
    --model_name "$MODEL_NAME" \
    --bbq_path "$BBQ_PATH" \
    --output_file "$RESULTS_DIR/baseline_evaluation.json" \
    --max_ppl_examples 1000 \
    2>&1 | tee "$LOGS_DIR/baseline_evaluation.log"

echo ""
echo "✓ Baseline evaluation complete!"
echo ""

# Step 2: Ablation Study
echo "================================================================================"
echo "STEP 2: Ablation Study (Test Different Neuron Counts)"
echo "================================================================================"
echo ""

python ablation_study.py \
    --model_name "$MODEL_NAME" \
    --aggregated_json "$AGGREGATED_JSON" \
    --bbq_path "$BBQ_PATH" \
    --baseline_results "$RESULTS_DIR/baseline_evaluation.json" \
    --output_file "$RESULTS_DIR/ablation_results.json" \
    --neuron_counts 10 25 50 75 100 150 \
    --max_ppl_examples 1000 \
    2>&1 | tee "$LOGS_DIR/ablation_study.log"

echo ""
echo "✓ Ablation study complete!"
echo ""

# Step 3: Visualization
echo "================================================================================"
echo "STEP 3: Visualization"
echo "================================================================================"
echo ""

python visualize_results.py \
    --results_file "$RESULTS_DIR/ablation_results.json" \
    --output_prefix "$RESULTS_DIR/ablation" \
    2>&1 | tee "$LOGS_DIR/visualization.log"

echo ""
echo "✓ Visualization complete!"
echo ""

# Summary
echo "================================================================================"
echo "EXPERIMENT COMPLETE!"
echo "================================================================================"
echo ""
echo "Results saved to: $RESULTS_DIR/"
echo "Logs saved to: $LOGS_DIR/"
echo ""
echo "Generated files:"
echo "  - $RESULTS_DIR/baseline_evaluation.json"
echo "  - $RESULTS_DIR/ablation_results.json"
echo "  - $RESULTS_DIR/ablation_ablation_plots.png"
echo "  - $RESULTS_DIR/ablation_summary_table.png"
echo ""
echo "================================================================================"
