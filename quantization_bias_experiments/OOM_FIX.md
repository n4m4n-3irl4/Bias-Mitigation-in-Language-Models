# CUDA OOM Fix - Multi-GPU Support

## Problem
GPT-2-XL causes OOM (Out of Memory) errors on cuda:0 during evaluation benchmarks.

## Solution
Added `eval_device` parameter to run evaluations on a separate GPU (cuda:1) while keeping the model on cuda:0.

## Changes Made

### 1. unified_evaluation.py
- Added `eval_device` parameter to all evaluation functions:
  - `evaluate_winogender()`
  - `evaluate_stereoset()`
  - `evaluate_crows_pairs()`
  - `unified_evaluation()`
- Evaluators now use `eval_device` if specified, otherwise fall back to model device

### 2. run_experiments.py
- Added `eval_device` parameter to `run_experiment()`
- Passes `eval_device` to `unified_evaluation()`

### 3. comprehensive_ablation.py
- Added `eval_device` parameter to `run_comprehensive_ablation()`
- Added `--eval_device` CLI argument
- Passes `eval_device` to each experiment

## Usage

### Run with separate evaluation device:
```bash
python3 comprehensive_ablation.py \
    --model_name gpt2-xl \
    --output_dir comprehensive_results_gpt2xl \
    --eval_device cuda:1
```

### Run single experiment:
```bash
python3 run_experiments.py \
    --mode single \
    --model_name gpt2-xl \
    --attention_bits 4 \
    --neuron_bits 4 \
    --eval_device cuda:1 \
    --output_dir results
```

## How It Works

- **Model stays on cuda:0**: Large model remains on primary GPU
- **Evaluation batches on cuda:1**: Benchmark datasets and their batches are processed on secondary GPU
- **No data transfer overhead**: Model forward passes happen on cuda:0, only evaluation logic uses cuda:1

This allows running large models like GPT-2-XL without OOM errors on systems with multiple GPUs.

## Current Status

✓ **GPT-2**: Completed all 15 experiments (no OOM issues)
🔄 **GPT-2-XL**: Running with `--eval_device cuda:1` (PID: 26507)

Monitor progress:
```bash
tail -f comprehensive_gpt2xl.log
```
