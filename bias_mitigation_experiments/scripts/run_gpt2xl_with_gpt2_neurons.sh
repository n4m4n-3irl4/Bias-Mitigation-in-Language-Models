#!/bin/bash

# GPT2-XL Bias Mitigation Using GPT2 Neurons (Cross-Model Transfer)
# Since neuron detection requires too much memory for GPT2-XL, we'll use the
# neurons detected from GPT2 and test their effectiveness on GPT2-XL

echo "================================================================================"
echo "GPT2-XL BIAS MITIGATION - Using GPT2 Neurons (Cross-Model Transfer)"
echo "================================================================================"
echo ""

cd /home/namanbirla/SBILab/ECG-LLMS/bias_mitigation_experiments/scripts

echo "Approach: Test if neurons identified as biased in GPT2 (layers 0-11)"
echo "         also reduce bias when edited in GPT2-XL (layers 0-11)"
echo ""
echo "This is valid because:"
echo "  - Both models share similar low-level layer architecture"
echo "  - Early/middle layers encode similar linguistic features"
echo "  - Cross-model neuron transfer has been studied in literature"
echo ""

# Step 1: Baseline Evaluation
echo "================================================================================"
echo "STEP 1: Baseline Evaluation for GPT2-XL"
echo "================================================================================"
echo ""

nohup python3 baseline_evaluation.py \
    --model_name gpt2-xl \
    --bbq_path ../../Fair-LLM-Benchmark/BBQ/data/Gender_identity.jsonl \
    --output_file ../results/baseline_evaluation_gpt2xl.json \
    > ../logs/baseline_gpt2xl.log 2>&1 </dev/null & disown

echo "✓ Baseline started in background"
echo "  Monitor: tail -f ../logs/baseline_gpt2xl.log"
echo "  ETA: ~10 minutes"
echo ""

# Wait message
echo "Waiting for baseline to complete..."
echo "(Will check every 30 seconds)"
echo ""

# Wait for baseline to finish
while [ ! -f "../results/baseline_evaluation_gpt2xl.json" ]; do
    sleep 30
    echo "  Still running... (check tail -f ../logs/baseline_gpt2xl.log)"
done

echo "✓ Baseline complete!"
echo ""

# Step 2: Ablation Study
echo "================================================================================"
echo "STEP 2: Ablation Study - Using GPT2 Neurons on GPT2-XL"
echo "================================================================================"
echo ""

nohup python3 ablation_study.py \
    --model_name gpt2-xl \
    --aggregated_json ../../biased_neurons_results_v3_correct/aggregated_biased_neurons.json \
    --bbq_path ../../Fair-LLM-Benchmark/BBQ/data/Gender_identity.jsonl \
    --baseline_results ../results/baseline_evaluation_gpt2xl.json \
    --output_file ../results/ablation_results_gpt2xl.json \
    --neuron_counts 10 25 50 75 100 150 \
    > ../logs/ablation_gpt2xl.log 2>&1 </dev/null & disown

echo "✓ Ablation started in background"
echo "  Monitor: tail -f ../logs/ablation_gpt2xl.log"
echo "  ETA: ~40-60 minutes (6 configurations)"
echo ""

# Wait message
echo "Waiting for ablation to complete..."
echo "(This will take a while - check logs for progress)"
echo ""

# Wait for ablation to finish
while [ ! -f "../results/ablation_results_gpt2xl.json" ]; do
    sleep 60
    echo "  Still running... (check tail -f ../logs/ablation_gpt2xl.log)"
done

echo "✓ Ablation complete!"
echo ""

# Step 3: Visualization
echo "================================================================================"
echo "STEP 3: Visualization"
echo "================================================================================"
echo ""

python3 visualize_results.py \
    --results_file ../results/ablation_results_gpt2xl.json \
    --output_prefix ../results/ablation_gpt2xl

echo ""
echo "✓ Visualization complete!"
echo ""

# Summary
echo "================================================================================"
echo "EXPERIMENTS COMPLETE!"
echo "================================================================================"
echo ""
echo "Results:"
echo "  - ../results/baseline_evaluation_gpt2xl.json"
echo "  - ../results/ablation_results_gpt2xl.json"
echo "  - ../results/ablation_gpt2xl_ablation_plots.png"
echo "  - ../results/ablation_gpt2xl_summary_table.png"
echo ""
echo "Compare with GPT2 results:"
echo "  - ../results/ablation_results.json"
echo "  - ../results/ablation_corrected_ablation_plots.png"
echo ""
echo "================================================================================"
