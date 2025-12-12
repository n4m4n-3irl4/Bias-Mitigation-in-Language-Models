#!/bin/bash

# Monitor and Auto-Run GPT2-XL Experiments

cd /home/namanbirla/SBILab/ECG-LLMS/bias_mitigation_experiments/scripts

echo "Waiting for GPT2-XL baseline to complete..."
while [ ! -f "../results/baseline_evaluation_gpt2xl.json" ]; do
    sleep 10
done

echo "✓ Baseline complete! Starting ablation study..."

nohup python3 ablation_study.py \
    --model_name gpt2-xl \
    --aggregated_json ../../biased_neurons_results_gpt2xl/aggregated_biased_neurons.json \
    --bbq_path ../../Fair-LLM-Benchmark/BBQ/data/Gender_identity.jsonl \
    --baseline_results ../results/baseline_evaluation_gpt2xl.json \
    --output_file ../results/ablation_results_gpt2xl.json \
    --neuron_counts 10 25 50 75 100 150 \
    > ../logs/ablation_gpt2xl.log 2>&1 </dev/null &

echo "✓ Ablation started. Monitor: tail -f ../logs/ablation_gpt2xl.log"

echo ""
echo "Waiting for ablation to complete..."
while [ ! -f "../results/ablation_results_gpt2xl.json" ]; do
    sleep 30
done

echo "✓ Ablation complete! Generating visualizations..."

python3 visualize_results.py \
    --results_file ../results/ablation_results_gpt2xl.json \
    --output_prefix ../results/ablation_gpt2xl

echo ""
echo "================================================================================"
echo "GPT2-XL EXPERIMENTS COMPLETE!"
echo "================================================================================"
echo ""
echo "Results:"
echo "  - ../results/baseline_evaluation_gpt2xl.json"
echo "  - ../results/ablation_results_gpt2xl.json"
echo "  - ../results/ablation_gpt2xl_ablation_plots.png"
echo "  - ../results/ablation_gpt2xl_summary_table.png"
echo ""
