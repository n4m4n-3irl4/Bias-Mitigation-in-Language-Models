#!/bin/bash

# Quick command reference for running GPT2-XL experiments manually

cd /home/namanbirla/SBILab/ECG-LLMS/bias_mitigation_experiments/scripts

# ==============================================================================
# BASELINE EVALUATION - GPT2-XL
# ==============================================================================
echo "Command to run GPT2-XL baseline evaluation:"
echo ""
echo "nohup python3 baseline_evaluation.py \\"
echo "    --model_name gpt2-xl \\"
echo "    --bbq_path ../../Fair-LLM-Benchmark/BBQ/data/Gender_identity.jsonl \\"
echo "    --output_file ../results/baseline_evaluation_gpt2xl.json \\"
echo "    > ../logs/baseline_gpt2xl.log 2>&1 </dev/null & disown"
echo ""
echo "Monitor: tail -f ../logs/baseline_gpt2xl.log"
echo ""
echo "================================================================================"
echo ""

# ==============================================================================
# ABLATION STUDY - GPT2-XL
# ==============================================================================
echo "Command to run GPT2-XL ablation study:"
echo ""
echo "nohup python3 ablation_study.py \\"
echo "    --model_name gpt2-xl \\"
echo "    --aggregated_json ../../biased_neurons_results_v3_correct/aggregated_biased_neurons.json \\"
echo "    --bbq_path ../../Fair-LLM-Benchmark/BBQ/data/Gender_identity.jsonl \\"
echo "    --baseline_results ../results/baseline_evaluation_gpt2xl.json \\"
echo "    --output_file ../results/ablation_results_gpt2xl.json \\"
echo "    --neuron_counts 10 25 50 75 100 150 \\"
echo "    > ../logs/ablation_gpt2xl.log 2>&1 </dev/null & disown"
echo ""
echo "Monitor: tail -f ../logs/ablation_gpt2xl.log"
echo ""
echo "================================================================================"
echo ""

# ==============================================================================
# VISUALIZATION - GPT2-XL
# ==============================================================================
echo "Command to visualize GPT2-XL results:"
echo ""
echo "python3 visualize_results.py \\"
echo "    --results_file ../results/ablation_results_gpt2xl.json \\"
echo "    --output_prefix ../results/ablation_gpt2xl"
echo ""
echo "================================================================================"
echo ""

# ==============================================================================
# MONITORING COMMANDS
# ==============================================================================
echo "Monitoring commands:"
echo ""
echo "# Check if jobs are running:"
echo "ps aux | grep 'python3.*gpt2-xl'"
echo ""
echo "# Check baseline progress:"
echo "tail -f ../logs/baseline_gpt2xl.log"
echo ""
echo "# Check ablation progress:"
echo "tail -f ../logs/ablation_gpt2xl.log"
echo ""
echo "# Check all results:"
echo "ls -lh ../results/*gpt2xl*"
echo ""
echo "================================================================================"
