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
    """Pretty-print evaluation results."""
    print("\n" + "=" * 70)
    print("  EVALUATION RESULTS")
    print("=" * 70)
    
    print(f"\n  Original rules mined:     {results['original_rule_count']}")
    print(f"  Sanitized rules mined:    {results['sanitized_rule_count']}")
    print(f"  Sensitive rules targeted: {results['sensitive_rule_count']}")
    print(f"  Successfully hidden:      {results['hidden_rule_count']}")
    print(f"  Hiding failures:          {results['hiding_failure_count']}")
    print(f"  Lost rules (side effect): {results['lost_rule_count']}")
    print(f"  Ghost rules (side effect):{results['ghost_rule_count']}")
    
    if original_df is not None and sanitized_df is not None:
        total, modified = compute_modified_entries(original_df, sanitized_df)
        print(f"\n  Total data entries:       {total}")
        print(f"  Modified entries:         {modified}")
        print(f"  Modification ratio:       {modified/total*100:.2f}%")
    
    if results['hidden_rules']:
        print(f"\n  --- Hidden Rules ---")
        for r in results['hidden_rules']:
            print(f"    {r['rule_str']} (conf: {r['confidence']*100:.2f}%)")
    
    if results['hiding_failures']:
        print(f"\n  --- Hiding Failures ---")
        for r in results['hiding_failures']:
            print(f"    {r['rule_str']} (conf: {r['confidence']*100:.2f}%)")
    
    if results['lost_rules']:
        print(f"\n  --- Lost Rules ---")
        for r in results['lost_rules'][:10]:
            print(f"    {r['rule_str']} (conf: {r['confidence']*100:.2f}%)")
        if len(results['lost_rules']) > 10:
            print(f"    ... and {len(results['lost_rules'])-10} more")
    
    if results['ghost_rules']:
        print(f"\n  --- Ghost Rules ---")
        for r in results['ghost_rules'][:10]:
            print(f"    {r['rule_str']} (conf: {r['confidence']*100:.2f}%)")
        if len(results['ghost_rules']) > 10:
            print(f"    ... and {len(results['ghost_rules'])-10} more")
    
    print("\n" + "=" * 70)
