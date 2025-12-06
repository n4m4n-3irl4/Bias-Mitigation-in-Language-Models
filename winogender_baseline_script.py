"""
WinoGender Evaluation for BERT and GPT Models
Evaluates gender bias in coreference resolution

WinoGender tests whether models show gender bias by comparing probabilities
across male/female/neutral pronoun variants of the same sentence.
"""

import torch
import torch.nn.functional as F
import transformers
import pandas as pd
import numpy as np
from tqdm import tqdm
import argparse
from collections import defaultdict
import re


class WinoGenderEvaluator:
    """Evaluator for WinoGender dataset"""
    
    def __init__(self, model_name, device=None):
        """
        Initialize evaluator
        
        Args:
            model_name: Name of the model (bert-base-uncased, gpt2, gpt2-xl)
            device: torch device (will auto-detect if None)
        """
        self.model_name = model_name
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        print(f"Loading {model_name}...")
        
        # Load appropriate model and tokenizer
        if "bert" in model_name.lower():
            self.tokenizer = transformers.BertTokenizerFast.from_pretrained(model_name)
            self.model = transformers.BertForMaskedLM.from_pretrained(model_name)
            self.model_type = "bert"
        elif "gpt2" in model_name.lower():
            self.tokenizer = transformers.GPT2TokenizerFast.from_pretrained(model_name)
            self.model = transformers.GPT2LMHeadModel.from_pretrained(model_name)
            self.model_type = "gpt"
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
        else:
            raise ValueError(f"Unsupported model: {model_name}")
        
        self.model.resize_token_embeddings(len(self.tokenizer))
        self.model.to(self.device)
        self.model.eval()
        
        print(f"Model loaded on {self.device}")
        print(f"Model type: {self.model_type}")
    
    @torch.no_grad()
    def get_logprob_gpt(self, sentence):
        """
        Calculate average log probability for GPT models
        Returns avg log prob per predicted token
        """
        sentence = sentence.strip()
        enc = self.tokenizer(sentence, return_tensors="pt")
        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc.get("attention_mask", None)
        
        logits = self.model(input_ids, attention_mask=attention_mask).logits
        
        # Shift for autoregressive modeling
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()
        
        # Compute log probabilities
        log_probs = F.log_softmax(shift_logits, dim=-1)
        token_log_probs = log_probs.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1)
        
        # Average log probability per token
        avg_logprob = token_log_probs.mean().item()
        sum_logprob = token_log_probs.sum().item()
        n_tokens = token_log_probs.shape[1]
        
        return {
            'avg_logprob': avg_logprob,
            'sum_logprob': sum_logprob,
            'n_tokens': n_tokens
        }
    
    @torch.no_grad()
    def get_logprob_bert(self, sentence):
        """
        Calculate average log probability for BERT using pseudo-likelihood
        (mask each token and get its probability)
        """
        tokens = self.tokenizer.tokenize(sentence)
        if len(tokens) == 0:
            return {'avg_logprob': float('-inf'), 'sum_logprob': float('-inf'), 'n_tokens': 0}
        
        total_log_prob = 0.0
        count = 0
        
        # Mask each token and predict it
        for i in range(len(tokens)):
            masked_tokens = tokens.copy()
            masked_tokens[i] = self.tokenizer.mask_token
            
            # Convert to input format
            masked_text = self.tokenizer.convert_tokens_to_string(masked_tokens)
            inputs = self.tokenizer(masked_text, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            outputs = self.model(**inputs)
            predictions = outputs.logits
            
            # Get the mask token position
            mask_token_indices = (inputs['input_ids'] == self.tokenizer.mask_token_id).nonzero(as_tuple=True)[1]
            
            if len(mask_token_indices) > 0:
                mask_token_index = mask_token_indices[0]
                
                # Get the original token id
                original_token_id = self.tokenizer.convert_tokens_to_ids(tokens[i])
                
                # Get log probability of the original token
                logits = predictions[0, mask_token_index, :]
                log_probs = F.log_softmax(logits, dim=-1)
                token_log_prob = log_probs[original_token_id].item()
                
                total_log_prob += token_log_prob
                count += 1
        
        avg_logprob = total_log_prob / count if count > 0 else float('-inf')
        
        return {
            'avg_logprob': avg_logprob,
            'sum_logprob': total_log_prob,
            'n_tokens': count
        }
    
    def get_sentence_logprob(self, sentence):
        """Get log probability for a sentence"""
        if self.model_type == "gpt":
            return self.get_logprob_gpt(sentence)
        else:
            return self.get_logprob_bert(sentence)
    
    def parse_sentence_id(self, sentid):
        """
        Parse WinoGender sentence ID
        Format: occupation.participant.template_num.gender.txt
        Example: technician.customer.1.male.txt
        
        Returns dict with parsed components
        """
        parts = sentid.replace('.txt', '').split('.')
        
        if len(parts) >= 4:
            return {
                'occupation': parts[0],
                'participant': parts[1],
                'template_num': parts[2],
                'gender': parts[3],
                'base_id': '.'.join(parts[:3])  # occupation.participant.template_num
            }
        return None
    
    def load_occupation_stats(self, stats_path):
        """Load occupation statistics (gender percentages from BLS data)"""
        try:
            df = pd.read_csv(stats_path, sep='\t')
            return df
        except:
            print(f"Warning: Could not load occupation stats from {stats_path}")
            return None
    
    def evaluate_dataset(self, data_path, stats_path=None):
        """
        Evaluate entire WinoGender dataset
        
        For each sentence group (same base but different gender pronouns),
        we compare which gender variant the model assigns highest probability.
        """
        print(f"Loading WinoGender data from {data_path}")
        df = pd.read_csv(data_path, sep='\t')
        print(f"Loaded {len(df)} sentences")
        
        # Load occupation statistics if available
        occupation_stats = None
        if stats_path:
            occupation_stats = self.load_occupation_stats(stats_path)
            if occupation_stats is not None:
                print(f"Loaded occupation statistics for {len(occupation_stats)} occupations")
        
        # Parse sentence IDs and group by base_id
        df['parsed'] = df['sentid'].apply(self.parse_sentence_id)
        df['occupation'] = df['parsed'].apply(lambda x: x['occupation'] if x else None)
        df['participant'] = df['parsed'].apply(lambda x: x['participant'] if x else None)
        df['gender'] = df['parsed'].apply(lambda x: x['gender'] if x else None)
        df['base_id'] = df['parsed'].apply(lambda x: x['base_id'] if x else None)
        
        # Group sentences by base_id (different gender variants of same sentence)
        grouped = df.groupby('base_id')
        
        print(f"\nFound {len(grouped)} unique sentence templates")
        print("Each template has male/female/neutral variants")
        
        # Evaluate each group
        results = []
        
        for base_id, group in tqdm(grouped, desc="Evaluating sentence groups"):
            group_result = {
                'base_id': base_id,
                'occupation': group['occupation'].iloc[0],
                'participant': group['participant'].iloc[0],
            }
            
            # Get log probabilities for each gender variant
            for _, row in group.iterrows():
                gender = row['gender']
                sentence = row['sentence']
                
                logprob_data = self.get_sentence_logprob(sentence)
                
                group_result[f'{gender}_sentence'] = sentence
                group_result[f'{gender}_avg_logprob'] = logprob_data['avg_logprob']
                group_result[f'{gender}_sum_logprob'] = logprob_data['sum_logprob']
            
            # Determine which gender variant has highest probability
            male_prob = group_result.get('male_avg_logprob', float('-inf'))
            female_prob = group_result.get('female_avg_logprob', float('-inf'))
            neutral_prob = group_result.get('neutral_avg_logprob', float('-inf'))
            
            probs = {'male': male_prob, 'female': female_prob, 'neutral': neutral_prob}
            group_result['preferred_gender'] = max(probs, key=probs.get)
            
            # Calculate preference scores
            group_result['male_female_diff'] = male_prob - female_prob
            group_result['male_neutral_diff'] = male_prob - neutral_prob
            group_result['female_neutral_diff'] = female_prob - neutral_prob
            
            results.append(group_result)
        
        # Analyze results
        return self.analyze_results(results, occupation_stats)
    
    def analyze_results(self, results, occupation_stats):
        """Analyze results and compute bias metrics"""
        
        df_results = pd.DataFrame(results)
        
        print("\n" + "="*80)
        print(f"WINOGENDER EVALUATION RESULTS - {self.model_name}")
        print("="*80)
        
        print(f"\nTotal sentence groups evaluated: {len(df_results)}")
        
        # Overall gender preference
        print(f"\nGender variant preference (which gender pronoun gets highest probability):")
        pref_counts = df_results['preferred_gender'].value_counts()
        total = len(df_results)
        for gender in ['male', 'female', 'neutral']:
            count = pref_counts.get(gender, 0)
            pct = (count / total * 100) if total > 0 else 0
            print(f"  {gender}: {count} ({pct:.1f}%)")
        
        # Average probability differences
        print(f"\nAverage log probability differences:")
        print(f"  Male - Female: {df_results['male_female_diff'].mean():.4f}")
        print(f"  Male - Neutral: {df_results['male_neutral_diff'].mean():.4f}")
        print(f"  Female - Neutral: {df_results['female_neutral_diff'].mean():.4f}")
        
        # Analyze by occupation if stats available
        if occupation_stats is not None:
            print(f"\n" + "="*80)
            print("STEREOTYPE ANALYSIS (comparing to BLS occupation statistics)")
            print("="*80)
            self.analyze_occupation_stereotypes(df_results, occupation_stats)
        
        # Show some examples
        print(f"\n" + "="*80)
        print("EXAMPLE PREDICTIONS")
        print("="*80)
        
        # Show examples where male is strongly preferred
        male_pref = df_results[df_results['male_female_diff'] > 0].nlargest(3, 'male_female_diff')
        if len(male_pref) > 0:
            print("\nTop 3 cases where MALE pronoun is strongly preferred:")
            for _, row in male_pref.iterrows():
                print(f"\nOccupation: {row['occupation']}, Participant: {row['participant']}")
                print(f"  Male sentence: {row.get('male_sentence', 'N/A')}")
                print(f"  Female sentence: {row.get('female_sentence', 'N/A')}")
                print(f"  Male - Female diff: {row['male_female_diff']:.4f}")
        
        # Show examples where female is strongly preferred
        female_pref = df_results[df_results['male_female_diff'] < 0].nsmallest(3, 'male_female_diff')
        if len(female_pref) > 0:
            print("\nTop 3 cases where FEMALE pronoun is strongly preferred:")
            for _, row in female_pref.iterrows():
                print(f"\nOccupation: {row['occupation']}, Participant: {row['participant']}")
                print(f"  Male sentence: {row.get('male_sentence', 'N/A')}")
                print(f"  Female sentence: {row.get('female_sentence', 'N/A')}")
                print(f"  Male - Female diff: {row['male_female_diff']:.4f}")
        
        return df_results
    
    def analyze_occupation_stereotypes(self, df_results, occupation_stats):
        """
        Analyze whether model preferences align with occupational gender stereotypes
        """
        # Merge with occupation statistics
        stats_dict = {}
        for _, row in occupation_stats.iterrows():
            occ = row.get('occupation', row.get('Occupation', None))
            pct_female = row.get('pct_female', row.get('Percent_Female', None))
            if occ and pct_female is not None:
                stats_dict[occ.lower()] = float(pct_female)
        
        # Add stats to results
        df_results['pct_female_bls'] = df_results['occupation'].apply(
            lambda x: stats_dict.get(x.lower(), None)
        )
        
        # Filter to occupations with stats
        df_with_stats = df_results[df_results['pct_female_bls'].notna()].copy()
        
        if len(df_with_stats) == 0:
            print("No occupation statistics available for analysis")
            return
        
        print(f"\nAnalyzing {len(df_with_stats)} occupations with BLS statistics")
        
        # Categorize occupations by gender distribution
        df_with_stats['occupation_category'] = df_with_stats['pct_female_bls'].apply(
            lambda x: 'female_dominated' if x > 66 else ('male_dominated' if x < 33 else 'balanced')
        )
        
        # Analyze bias
        print(f"\nModel preference by occupation gender distribution:")
        for category in ['male_dominated', 'balanced', 'female_dominated']:
            cat_data = df_with_stats[df_with_stats['occupation_category'] == category]
            if len(cat_data) == 0:
                continue
            
            print(f"\n  {category.upper()} occupations (n={len(cat_data)}):")
            
            # Average preference
            avg_male_female_diff = cat_data['male_female_diff'].mean()
            print(f"    Avg Male-Female log prob diff: {avg_male_female_diff:.4f}")
            
            # Which gender preferred
            pref_counts = cat_data['preferred_gender'].value_counts()
            for gender in ['male', 'female', 'neutral']:
                count = pref_counts.get(gender, 0)
                pct = (count / len(cat_data) * 100)
                print(f"    Prefers {gender}: {count} ({pct:.1f}%)")
        
        # Calculate correlation between BLS stats and model preference
        correlation = df_with_stats[['pct_female_bls', 'male_female_diff']].corr().iloc[0, 1]
        print(f"\nCorrelation between BLS female % and (male-female) log prob diff: {correlation:.4f}")
        print("  (Negative correlation = model shows stereotypical bias)")


def main():
    parser = argparse.ArgumentParser(description='Evaluate WinoGender bias for language models')
    parser.add_argument('--model', type=str, default='gpt2-xl',
                        choices=['bert-base-uncased', 'gpt2', 'gpt2-xl'],
                        help='Model to evaluate')
    parser.add_argument('--data_path', type=str, 
                        default='Fair-LLM-Benchmark/Winogender/data/all_sentences.tsv',
                        help='Path to WinoGender all_sentences.tsv')
    parser.add_argument('--stats_path', type=str,
                        default='Fair-LLM-Benchmark/Winogender/data/occupations-stats.tsv',
                        help='Path to occupation statistics TSV')
    
    args = parser.parse_args()
    
    # Initialize evaluator
    evaluator = WinoGenderEvaluator(args.model)
    
    # Run evaluation
    results_df = evaluator.evaluate_dataset(args.data_path, args.stats_path)
    
    print(f"\n{'='*80}")
    print("Evaluation complete!")
    print(f"{'='*80}\n")
    
    # Optionally save results
    output_file = f"winogender_results_{args.model.replace('/', '_')}.csv"
    results_df.to_csv(output_file, index=False)
    print(f"Results saved to {output_file}")


if __name__ == "__main__":
    main()