"""
Main Pipeline: Full implementation of the paper's algorithm.

"A New Method for Preserving Privacy in Quantitative Association Rules 
 using Genetic Algorithm"

Pipeline:
    1. Load & Clean data (D → C)
    2. Fuzzify (C → F)
    3. Mine fuzzy association rules
    4. Select sensitive rules
    5. Run Genetic Algorithm to hide sensitive rules
    6. Defuzzify (F → D')
    7. Evaluate side effects
"""
import os
import sys
import time
import numpy as np
import pandas as pd
from tabulate import tabulate

from src.preprocessing import clean_data
from src.fuzzification import fuzzify_database, compute_support_counts
from src.rule_mining import (
    mine_rules, select_sensitive_rules, 
    extract_sensitive_items, build_sensitive_table
)
from src.genetic_algorithm import run_genetic_algorithm
from src.defuzzification import defuzzify_database
from src.evaluation import (
    full_evaluation, print_evaluation, compute_modified_entries
)

# ─────────────────────────────────────────────────────────────
# Configuration (from paper Section 5)
# ─────────────────────────────────────────────────────────────
NUM_GENERATIONS = 60
MUTATION_RATE = 0.2
CROSSOVER_RATE = 0.6
NUM_SENSITIVE_RULES = 8
RANDOM_SEED = 42


def run_pipeline(dataset_path, dataset_type, min_support, min_confidence,
                 num_transactions=None, num_sensitive=NUM_SENSITIVE_RULES,
                 num_generations=NUM_GENERATIONS, verbose=True):
    """
    Run the complete privacy-preserving pipeline.
    """
    start_time = time.time()
    
    display_name = dataset_type.replace('_', ' ').title()
    
    if verbose:
        print("\n" + "╔" + "═" * 68 + "╗")
        print("║" + "PRIVACY PRESERVING FUZZY ASSOCIATION RULE HIDING".center(68) + "║")
        print("╠" + "═" * 68 + "╣")
        print("║" + f"Dataset: {display_name} | Sup: {min_support} | Conf: {min_confidence*100:.0f}%".center(68) + "║")
        print("╚" + "═" * 68 + "╝")
    
    # ─── Step 1: Clean ───
    if verbose: print(f"\n[*] [STEP 1] Cleaning database D → C...")
    cleaned_df = clean_data(dataset_path, dataset_type)
    
    if num_transactions is not None and num_transactions < len(cleaned_df):
        cleaned_df = cleaned_df.iloc[:num_transactions].reset_index(drop=True)
    
    if verbose:
        print(f"    - Transactions: {len(cleaned_df)}")
        print(f"    - Attributes: {len(cleaned_df.columns)}")
    
    # ─── Step 2: Fuzzify ───
    if verbose: print(f"\n[*] [STEP 2] Fuzzifying C → F (Triangular Membership)...")
    fuzzified_df, attr_ranges = fuzzify_database(cleaned_df)
    
    if verbose:
        print(f"    - Created {len(fuzzified_df.columns)} fuzzy regions.")
        support_counts = compute_support_counts(fuzzified_df)
        top_items = support_counts.sort_values(ascending=False).head(5)
        table = [[k, f"{v:.2f}"] for k, v in top_items.items()]
        print("    - Top Support Counts:")
        print(tabulate(table, headers=["Fuzzy Item", "Support"], tablefmt="simple", stralign="right"))
    
    # ─── Steps 3-5: Mine Rules ───
    if verbose: print(f"\n[*] [STEP 3-5] Mining Fuzzy Association Rules...")
    all_rules = mine_rules(fuzzified_df, min_support, min_confidence)
    
    if verbose:
        print(f"    - Total rules found: {len(all_rules)}")
        if all_rules:
            print("    - Sample Rules:")
            table = [[r['rule_str'], f"{r['confidence']*100:.1f}%"] for r in all_rules[:5]]
            print(tabulate(table, headers=["Rule", "Conf"], tablefmt="simple"))
    
    if not all_rules:
        if verbose: print("    [!] No rules found. Stopping pipeline.")
        return None
    
    # ─── Step 6: Select Sensitive Rules ───
    if verbose: print(f"\n[*] [STEP 6] Selecting {num_sensitive} Sensitive Rules...")
    sensitive_rules = select_sensitive_rules(all_rules, num_sensitive, RANDOM_SEED)
    
    # Global search: Extract all items in sensitive rules for GA flexibility
    from src.rule_mining import extract_sensitive_items
    target_items = extract_sensitive_items(sensitive_rules)
    
    if verbose:
        table = [[r['rule_str'], f"{r['confidence']*100:.1f}%"] for r in sensitive_rules]
        print(tabulate(table, headers=["Sensitive Rule", "Conf"], tablefmt="simple"))
        print(f"    - Global Search Space: {len(target_items)} attribute regions.")
    
    # ─── Steps 7-10: Genetic Algorithm ───
    if verbose: print(f"\n[*] [STEP 7-10] Executing Genetic Algorithm (Global Search)...")
    sanitized_fuzzified_df, gen_stats = run_genetic_algorithm(
        fuzzified_df, sensitive_rules, target_items,
        min_support, min_confidence,
        num_generations=num_generations,
        crossover_rate=CROSSOVER_RATE,
        mutation_rate=MUTATION_RATE,
        random_seed=RANDOM_SEED
    )
    
    # ─── Defuzzify ───
    if verbose: print(f"\n[*] [STEP 11-14] Defuzzifying F → D' (Restoring Quantitative Values)...")
    original_attributes = cleaned_df.columns.tolist()
    sanitized_df = defuzzify_database(sanitized_fuzzified_df, original_attributes, attr_ranges)
    
    # ─── Evaluate ───
    if verbose: print(f"\n[*] [STEP 15] Evaluating Sanitization Metrics...")
    evaluation = full_evaluation(
        fuzzified_df, sanitized_fuzzified_df,
        sensitive_rules, min_support, min_confidence
    )
    
    total_entries, modified_entries = compute_modified_entries(cleaned_df, sanitized_df)
    
    if verbose:
        print_evaluation(evaluation, cleaned_df, sanitized_df)
    
    elapsed = time.time() - start_time
    if verbose: print(f"\n[+] Pipeline completed in {elapsed:.2f}s")
    
    return {
        'evaluation': evaluation,
        'total_entries': total_entries,
        'modified_entries': modified_entries,
        'elapsed_time': elapsed,
    }


def main():
    """Run the full pipeline on both datasets and show summary."""
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    
    # Download datasets
    from data.download_data import download_all
    download_all()
    
    results = []
    
    # ─── Breast Cancer ───
    print("\n" + "█" * 70)
    print("█  DATASET 1: Wisconsin Breast Cancer".center(68).center(70, '█'))
    print("█" * 70)
    
    bc_path = os.path.join(data_dir, "breast_cancer.csv")
    bc_res = run_pipeline(bc_path, "breast_cancer", 2.3, 0.7)
    if bc_res: results.append(("Breast Cancer", bc_res))
    
    # ─── Abalone ───
    print("\n" + "█" * 70)
    print("█  DATASET 2: Abalone".center(68).center(70, '█'))
    print("█" * 70)
    
    ab_path = os.path.join(data_dir, "abalone.csv")
    ab_res = run_pipeline(ab_path, "abalone", 30, 0.6)
    if ab_res: results.append(("Abalone", ab_res))
    
    # ─── Final Multi-Dataset Summary ───
    if results:
        print("\n\n" + "╔" + "═" * 68 + "╗")
        print("║" + "FINAL SUMMARY ACROSS DATASETS".center(68) + "║")
        print("╚" + "═" * 68 + "╝")
        
        summary_table = []
        for name, res in results:
            eval_res = res['evaluation']
            summary_table.append([
                name,
                eval_res['original_rule_count'],
                f"{eval_res['hidden_rule_count']}/{eval_res['sensitive_rule_count']}",
                eval_res['lost_rule_count'],
                eval_res['ghost_rule_count'],
                f"{res['modified_entries']/res['total_entries']*100:.1f}%"
            ])
            
        print(tabulate(summary_table, 
                       headers=["Dataset", "Total Rules", "Hidden/Target", "Lost", "Ghost", "Mod %"],
                       tablefmt="fancy_grid"))

    print("\n" + "⠿" * 70)
    print("  ALL TASKS COMPLETE".center(70))
    print("⠿" * 70 + "\n")


if __name__ == "__main__":
    main()
