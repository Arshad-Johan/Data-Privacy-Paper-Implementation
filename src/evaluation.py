"""
Evaluation: Compute side effects and metrics

From the paper:
- Lost rules: rules in original DB but NOT in sanitized DB
- Ghost rules: rules in sanitized DB but NOT in original DB
- Modified entries: number of data entries changed
- Hiding failure: sensitive rules still discoverable after sanitization
"""
import numpy as np
import pandas as pd
from tabulate import tabulate
from src.rule_mining import mine_rules


def compute_lost_rules(original_rules, sanitized_rules):
    """
    Compute lost rules (side effect of hiding).
    
    Lost rules = rules that existed in the original but are missing
    from the sanitized database (excluding the sensitive rules we
    intentionally hid).
    
    Args:
        original_rules: List of rule dicts from original DB
        sanitized_rules: List of rule dicts from sanitized DB
    
    Returns:
        list: Lost rules
    """
    original_set = {r['rule_str'] for r in original_rules}
    sanitized_set = {r['rule_str'] for r in sanitized_rules}
    
    lost = original_set - sanitized_set
    return [r for r in original_rules if r['rule_str'] in lost]


def compute_ghost_rules(original_rules, sanitized_rules):
    """
    Compute ghost rules (side effect of hiding).
    
    Ghost rules = rules that appear in the sanitized DB but did NOT
    exist in the original DB.
    
    Args:
        original_rules: List of rule dicts from original DB
        sanitized_rules: List of rule dicts from sanitized DB
    
    Returns:
        list: Ghost rules
    """
    original_set = {r['rule_str'] for r in original_rules}
    sanitized_set = {r['rule_str'] for r in sanitized_rules}
    
    ghost = sanitized_set - original_set
    return [r for r in sanitized_rules if r['rule_str'] in ghost]


def compute_hiding_failure(sensitive_rules, sanitized_rules):
    """
    Compute hiding failure.
    
    Hiding failure = sensitive rules that are still discoverable
    after sanitization.
    
    Args:
        sensitive_rules: List of sensitive rule dicts
        sanitized_rules: List of rule dicts from sanitized DB
    
    Returns:
        list: Sensitive rules that failed to hide
    """
    sanitized_set = {r['rule_str'] for r in sanitized_rules}
    
    failures = [r for r in sensitive_rules if r['rule_str'] in sanitized_set]
    return failures


def compute_modified_entries(original_df, sanitized_df):
    """
    Count the number of modified entries.
    
    From paper Table 12: "Number of entries modified for total number of entries"
    
    Args:
        original_df: Original quantitative DataFrame
        sanitized_df: Sanitized quantitative DataFrame
    
    Returns:
        tuple: (total_entries, modified_entries)
    """
    # Ensure same shape
    assert original_df.shape == sanitized_df.shape, \
        f"Shape mismatch: {original_df.shape} vs {sanitized_df.shape}"
    
    total = original_df.shape[0] * original_df.shape[1]
    
    # Count entries where values differ (with tolerance for float comparison)
    diff = np.abs(original_df.values - sanitized_df.values) > 0.01
    modified = int(np.sum(diff))
    
    return total, modified


def full_evaluation(original_fuzzified_df, sanitized_fuzzified_df,
                    sensitive_rules, min_support, min_confidence):
    """
    Perform full evaluation of the sanitization.
    
    Args:
        original_fuzzified_df: Original fuzzified data
        sanitized_fuzzified_df: Sanitized fuzzified data
        sensitive_rules: List of sensitive rules that were targeted
        min_support: Minimum support threshold
        min_confidence: Minimum confidence threshold
    
    Returns:
        dict: Evaluation results with all metrics
    """
    # Mine rules from original data
    original_rules = mine_rules(original_fuzzified_df, min_support, min_confidence)
    
    # Mine rules from sanitized data
    sanitized_rules = mine_rules(sanitized_fuzzified_df, min_support, min_confidence)
    
    # Compute metrics
    lost = compute_lost_rules(original_rules, sanitized_rules)
    ghost = compute_ghost_rules(original_rules, sanitized_rules)
    failures = compute_hiding_failure(sensitive_rules, sanitized_rules)
    
    # Get sensitive rules that were successfully hidden
    sensitive_set = {r['rule_str'] for r in sensitive_rules}
    hidden = [r for r in sensitive_rules if r['rule_str'] not in 
              {r2['rule_str'] for r2 in sanitized_rules}]
    
    results = {
        'original_rule_count': len(original_rules),
        'sanitized_rule_count': len(sanitized_rules),
        'sensitive_rule_count': len(sensitive_rules),
        'hidden_rule_count': len(hidden),
        'lost_rule_count': len(lost),
        'ghost_rule_count': len(ghost),
        'hiding_failure_count': len(failures),
        'lost_rules': lost,
        'ghost_rules': ghost,
        'hidden_rules': hidden,
        'hiding_failures': failures,
        'original_rules': original_rules,
        'sanitized_rules': sanitized_rules,
    }
    
    return results


def print_evaluation(results, original_df=None, sanitized_df=None):
    """Pretty-print evaluation results using tabulate."""
    print("\n" + "╔" + "═" * 68 + "╗")
    print("║" + "EVALUATION RESULTS".center(68) + "║")
    print("╚" + "═" * 68 + "╝")
    
    # 1. Core Metrics Table
    metrics_data = [
        ["Original Rules Mined", results['original_rule_count']],
        ["Sanitized Rules Mined", results['sanitized_rule_count']],
        ["Sensitive Rules Targeted", results['sensitive_rule_count']],
        ["Successfully Hidden", results['hidden_rule_count']],
        ["Hiding Failures", results['hiding_failure_count']],
        ["Lost Rules (Side Effect)", results['lost_rule_count']],
        ["Ghost Rules (Side Effect)", results['ghost_rule_count']]
    ]
    
    if original_df is not None and sanitized_df is not None:
        total, modified = compute_modified_entries(original_df, sanitized_df)
        metrics_data.extend([
            ["Total Data Entries", total],
            ["Modified Entries", modified],
            ["Modification Ratio", f"{modified/total*100:.2f}%"]
        ])
    
    print("\n" + tabulate(metrics_data, headers=["Metric", "Value"], tablefmt="grid"))
    
    # 2. Detailed Rule Lists (truncated if too many)
    def print_rule_list(title, rules, max_show=8):
        if not rules:
            return
        print(f"\n[+] {title} ({len(rules)}):")
        table_rows = []
        for r in rules[:max_show]:
            table_rows.append([r['rule_str'], f"{r['confidence']*100:.2f}%"])
        
        if len(rules) > max_show:
            table_rows.append(["...", "..."])
            
        print(tabulate(table_rows, headers=["Rule", "Confidence"], tablefmt="simple"))

    print_rule_list("HIDDEN RULES", results['hidden_rules'])
    print_rule_list("HIDING FAILURES", results['hiding_failures'])
    print_rule_list("LOST RULES", results['lost_rules'])
    print_rule_list("GHOST RULES", results['ghost_rules'])
    
    print("\n" + "=" * 70)
