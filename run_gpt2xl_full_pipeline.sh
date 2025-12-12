#!/bin/bash

# GPT2-XL Biased Neuron Detection Pipeline
# Complete workflow: Detection -> Aggregation -> Mitigation Experiments

echo "================================================================================"
echo "GPT2-XL NEURON DETECTION & MITIGATION PIPELINE"
echo "================================================================================"
echo ""

# Configuration
MODEL_NAME="gpt2-xl"
BBQ_PATH="Fair-LLM-Benchmark/BBQ/data/Gender_identity.jsonl"
DETECTION_OUTPUT_DIR="biased_neurons_results_gpt2xl"
MAX_EXAMPLES=50  # Same as GPT2 for fair comparison
IG_STEPS=20
TOP_K=50

echo "Configuration:"
echo "  Model: $MODEL_NAME"
echo "  BBQ Dataset: $BBQ_PATH"
echo "  Output Directory: $DETECTION_OUTPUT_DIR"
echo "  Max Examples: $MAX_EXAMPLES"
echo "  IG Steps: $IG_STEPS"
echo ""

# ==============================================================================
# STEP 1: DETECT BIASED NEURONS (using Integrated Gradients)
# ==============================================================================
echo "================================================================================"
echo "STEP 1: Detecting Biased Neurons in GPT2-XL"
echo "================================================================================"
echo "This will take ~20-40 minutes for 50 examples"
echo ""

nohup python3 detect_biased_neurons_v2.py \
    --bias_data_path "$BBQ_PATH" \
    --output_dir "$DETECTION_OUTPUT_DIR" \
    --model_name "$MODEL_NAME" \
    --bias_category gender \
    --max_examples $MAX_EXAMPLES \
    --ig_steps $IG_STEPS \
    --top_k_neurons $TOP_K \
    > "$DETECTION_OUTPUT_DIR/detection.log" 2>&1 </dev/null & disown

DETECTION_PID=$!

echo "✓ Neuron detection started in background"
echo "  Log file: $DETECTION_OUTPUT_DIR/detection.log"
echo "  Monitor: tail -f $DETECTION_OUTPUT_DIR/detection.log"
echo ""
echo "Expected output files:"
echo "  - $DETECTION_OUTPUT_DIR/biased_neurons_gender.jsonl"
echo ""
echo "================================================================================"
echo ""

# ==============================================================================
# STEP 2: AGGREGATE NEURON RESULTS
# ==============================================================================
echo "================================================================================"
echo "STEP 2: Aggregate Neurons (Run After Detection Completes)"
echo "================================================================================"
echo ""
echo "After detection completes (~30-40 min), run:"
echo ""
echo "python3 aggregate_biased_neurons.py \\"
echo "    --results_file $DETECTION_OUTPUT_DIR/biased_neurons_gender.jsonl \\"
echo "    --output_file $DETECTION_OUTPUT_DIR/aggregated_biased_neurons.json \\"
echo "    --threshold_percentile 80"
echo ""
echo "================================================================================"
echo ""

# ==============================================================================
# STEP 3: BASELINE EVALUATION
# ==============================================================================
echo "================================================================================"
echo "STEP 3: Baseline Evaluation (Run After Aggregation)"
echo "================================================================================"
echo ""
echo "After aggregation completes, run:"
echo ""
echo "cd bias_mitigation_experiments/scripts"
echo ""
echo "nohup python3 baseline_evaluation.py \\"
echo "    --model_name $MODEL_NAME \\"
echo "    --bbq_path ../../$BBQ_PATH \\"
echo "    --output_file ../results/baseline_evaluation_gpt2xl.json \\"
echo "    > ../logs/baseline_gpt2xl.log 2>&1 </dev/null & disown"
echo ""
echo "================================================================================"
echo ""

# ==============================================================================
# STEP 4: ABLATION STUDY
# ==============================================================================
echo "================================================================================"
echo "STEP 4: Ablation Study (Run After Baseline)"
echo "================================================================================"
echo ""
echo "After baseline completes, run:"
echo ""
echo "nohup python3 ablation_study.py \\"
echo "    --model_name $MODEL_NAME \\"
echo "    --aggregated_json ../../$DETECTION_OUTPUT_DIR/aggregated_biased_neurons.json \\"
echo "    --bbq_path ../../$BBQ_PATH \\"
echo "    --baseline_results ../results/baseline_evaluation_gpt2xl.json \\"
echo "    --output_file ../results/ablation_results_gpt2xl.json \\"
echo "    --neuron_counts 10 25 50 75 100 150 \\"
echo "    > ../logs/ablation_gpt2xl.log 2>&1 </dev/null & disown"
echo ""
echo "================================================================================"
echo ""

# ==============================================================================
# MONITORING
# ==============================================================================
echo "================================================================================"
echo "MONITORING COMMANDS"
echo "================================================================================"
echo ""
echo "# Check neuron detection progress:"
echo "tail -f $DETECTION_OUTPUT_DIR/detection.log"
echo ""
echo "# Check if detection is running:"
echo "ps aux | grep 'python3.*detect_biased_neurons'"
echo ""
echo "# Check detection output:"
echo "ls -lh $DETECTION_OUTPUT_DIR/"
echo ""
echo "# Count detected examples:"
echo "wc -l $DETECTION_OUTPUT_DIR/biased_neurons_gender.jsonl"
echo ""
echo "================================================================================"
echo ""
echo "CURRENT STATUS: Neuron detection for GPT2-XL is running in background"
echo "ETA: ~30-40 minutes for 50 examples"
echo "================================================================================"
