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
    
    Args:
        dataset_path: Path to dataset CSV
        dataset_type: "breast_cancer" or "abalone"
        min_support: Minimum support threshold
        min_confidence: Minimum confidence threshold (as fraction, e.g., 0.7)
        num_transactions: Number of transactions to use (None = all)
        num_sensitive: Number of sensitive rules to select
        num_generations: Number of GA generations
        verbose: Print detailed output
    
    Returns:
        dict: Results including all metrics, rules, and data
    """
    start_time = time.time()
    
    if verbose:
        print("\n" + "=" * 70)
        print(f"  PRIVACY PRESERVING FUZZY ASSOCIATION RULE HIDING")
        print(f"  Dataset: {dataset_type} | Min Support: {min_support} | "
              f"Min Confidence: {min_confidence*100:.0f}%")
        print("=" * 70)
    
    # ─── Step 1: Clean ───
    if verbose:
        print("\n[STEP 1] Cleaning database D → C")
    cleaned_df = clean_data(dataset_path, dataset_type)
    
    if num_transactions is not None and num_transactions < len(cleaned_df):
        cleaned_df = cleaned_df.iloc[:num_transactions].reset_index(drop=True)
    
    if verbose:
        print(f"  Transactions: {len(cleaned_df)}, Attributes: {len(cleaned_df.columns)}")
        print(f"  Columns: {list(cleaned_df.columns)}")
    
    # ─── Step 2: Fuzzify ───
    if verbose:
        print("\n[STEP 2] Fuzzifying C → F (triangular membership, 3 regions per attr)")
    fuzzified_df, attr_ranges = fuzzify_database(cleaned_df)
    
    if verbose:
        print(f"  Fuzzy regions: {len(fuzzified_df.columns)}")
        support_counts = compute_support_counts(fuzzified_df)
        print(f"  Support counts (top 10):")
        top_items = support_counts.sort_values(ascending=False).head(10)
        for item, count in top_items.items():
            print(f"    {item}: {count:.2f}")
    
    # ─── Steps 3-5: Mine Rules ───
    if verbose:
        print(f"\n[STEP 3-5] Mining fuzzy association rules")
    all_rules = mine_rules(fuzzified_df, min_support, min_confidence)
    
    if verbose:
        print(f"  Total rules found: {len(all_rules)}")
        if all_rules:
            print(f"  Sample rules:")
            for r in all_rules[:5]:
                print(f"    {r['rule_str']} (conf: {r['confidence']*100:.2f}%)")
    
    if not all_rules:
        if verbose:
            print("  [WARNING] No rules found! Try adjusting min_support/min_confidence.")
        return {
            'original_rules': [],
            'sensitive_rules': [],
            'sanitized_rules': [],
            'evaluation': None,
            'cleaned_df': cleaned_df,
            'sanitized_df': cleaned_df.copy(),
            'total_entries': len(cleaned_df) * len(cleaned_df.columns),
            'modified_entries': 0,
        }
    
    # ─── Step 6: Select Sensitive Rules ───
    if verbose:
        print(f"\n[STEP 6] Selecting {num_sensitive} sensitive rules (random)")
    sensitive_rules = select_sensitive_rules(all_rules, num_sensitive, RANDOM_SEED)
    sensitive_items = extract_sensitive_items(sensitive_rules)
    
    if verbose:
        print(f"  Sensitive rules ({len(sensitive_rules)}):")
        for r in sensitive_rules:
            print(f"    {r['rule_str']} (conf: {r['confidence']*100:.2f}%)")
        print(f"  Sensitive items: {sensitive_items}")
    
    # ─── Steps 7-10: Genetic Algorithm ───
    if verbose:
        print(f"\n[STEP 7-10] Running Genetic Algorithm")
        print(f"  Generations: {num_generations}, Crossover: {CROSSOVER_RATE}, "
              f"Mutation: {MUTATION_RATE}")
    
    sanitized_fuzzified_df, gen_stats = run_genetic_algorithm(
        fuzzified_df, sensitive_rules, sensitive_items,
        min_support, min_confidence,
        num_generations=num_generations,
        crossover_rate=CROSSOVER_RATE,
        mutation_rate=MUTATION_RATE,
        random_seed=RANDOM_SEED
    )
    
    # ─── Defuzzify ───
    if verbose:
        print(f"\n[STEP 11-14] Defuzzifying F → D' (centroid method)")
    original_attributes = cleaned_df.columns.tolist()
    sanitized_df = defuzzify_database(sanitized_fuzzified_df, original_attributes, attr_ranges)
    
    # ─── Evaluate ───
    if verbose:
        print(f"\n[STEP 15] Evaluating sanitization results")
    evaluation = full_evaluation(
        fuzzified_df, sanitized_fuzzified_df,
        sensitive_rules, min_support, min_confidence
    )
    
    total_entries, modified_entries = compute_modified_entries(cleaned_df, sanitized_df)
    
    if verbose:
        print_evaluation(evaluation, cleaned_df, sanitized_df)
    
    elapsed = time.time() - start_time
    if verbose:
        print(f"\n  Pipeline completed in {elapsed:.2f}s")
    
    return {
        'original_rules': all_rules,
        'sensitive_rules': sensitive_rules,
        'sanitized_rules': evaluation['sanitized_rules'],
        'evaluation': evaluation,
        'cleaned_df': cleaned_df,
        'sanitized_df': sanitized_df,
        'fuzzified_df': fuzzified_df,
        'sanitized_fuzzified_df': sanitized_fuzzified_df,
        'attr_ranges': attr_ranges,
        'generation_stats': gen_stats,
        'total_entries': total_entries,
        'modified_entries': modified_entries,
        'elapsed_time': elapsed,
    }


def main():
    """Run the full pipeline on both datasets."""
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    
    # Download datasets if needed
    from data.download_data import download_all
    download_all()
    
    # ─── Breast Cancer Dataset ───
    print("\n" + "#" * 70)
    print("#  DATASET 1: Wisconsin Breast Cancer")
    print("#" * 70)
    
    bc_path = os.path.join(data_dir, "breast_cancer.csv")
    bc_results = run_pipeline(
        bc_path, "breast_cancer",
        min_support=2.3,    # From paper: "Minimum support for breast cancer was 2.3"
        min_confidence=0.7, # 70%
        num_transactions=None,  # Use all
    )
    
    # ─── Abalone Dataset ───
    print("\n" + "#" * 70)
    print("#  DATASET 2: Abalone")
    print("#" * 70)
    
    ab_path = os.path.join(data_dir, "abalone.csv")
    ab_results = run_pipeline(
        ab_path, "abalone",
        min_support=30,     # From paper: "Minimum support for abalone was 30"
        min_confidence=0.6, # 60%
        num_transactions=None,
    )
    
    print("\n" + "#" * 70)
    print("#  ALL DONE")
    print("#" * 70)


if __name__ == "__main__":
    main()
