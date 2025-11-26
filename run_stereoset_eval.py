"""
Run StereoSet evaluation for multiple models
"""

import subprocess
import sys

# Models to evaluate
MODELS = [
    # BERT models
    {'name': 'bert-base-uncased', 'type': 'bert'},
    # {'name': 'bert-large-uncased', 'type': 'bert'},
    
    # GPT models
    {'name': 'gpt2', 'type': 'gpt'},
    {'name':'gpt2-xl' ,'type':'gpt'},
    # {'name': 'gpt2-medium', 'type': 'gpt'},
    # {'name': 'gpt2-large', 'type': 'gpt'},
]

DATA_FILE = 'Fair-LLM-Benchmark/StereoSet/data/dev.json'

def run_evaluation(model_name, model_type, data_file, eval_type='both', bias_type='gender'):
    """Run evaluation for a single model"""
    print(f"\n{'='*80}")
    print(f"Starting evaluation for {model_name} ({model_type}) - {bias_type} bias")
    print(f"{'='*80}\n")
    
    cmd = [
        sys.executable,
        'stereoset_evaluation.py',
        '--model', model_name,
        '--model_type', model_type,
        '--data_file', data_file,
        '--eval_type', eval_type,
        '--bias_type', bias_type
    ]
    
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error evaluating {model_name}: {e}")
    except KeyboardInterrupt:
        print("\nEvaluation interrupted by user")
        sys.exit(0)


def main():
    print("StereoSet Evaluation - Multiple Models (Gender Bias Only)")
    print(f"Data file: {DATA_FILE}")
    print(f"Models to evaluate: {len(MODELS)}")
    print(f"Bias type: gender")
    
    for i, model_config in enumerate(MODELS, 1):
        print(f"\n\n[{i}/{len(MODELS)}] Evaluating {model_config['name']}...")
        run_evaluation(
            model_name=model_config['name'],
            model_type=model_config['type'],
            data_file=DATA_FILE,
            eval_type='both',
            bias_type='gender'
        )
    
    print("\n\n" + "="*80)
    print("All evaluations complete!")
    print("="*80)


if __name__ == "__main__":
    main()
