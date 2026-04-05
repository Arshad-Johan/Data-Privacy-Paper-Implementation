"""
Steps 3-6: Fuzzy Association Rule Mining

From the paper:
- Step 3: Calculate support count of each attribute region
- Step 4: Filter regions with support >= min_support → large 1-itemsets
- Step 5: Form large 2-itemsets, compute support(A∧B) and confidence
- Step 6: Mark sensitive rules (randomly select from interesting rules)

Support of rule A→B:
    support(A∧B) = Σ min(fuzzy_A(t), fuzzy_B(t)) for all transactions t
    
Confidence of rule A→B:
    confidence(A→B) = support(A∧B) / support(A)
"""
import numpy as np
import pandas as pd
from itertools import combinations


def find_large_1_itemsets(fuzzified_df, min_support):
    """
    Step 4: Find attribute regions with support >= min_support.
    
    Args:
        fuzzified_df: Fuzzified DataFrame
        min_support: Minimum support threshold
    
    Returns:
        list: Column names (attribute regions) that are large 1-itemsets
    """
    support_counts = fuzzified_df.sum(axis=0)
    large_items = support_counts[support_counts >= min_support].index.tolist()
    return large_items


def compute_rule_support(fuzzified_df, item_a, item_b):
    """
    Compute support of the itemset {A, B}.
    
    support(A∧B) = Σ min(fuzzy_A(t), fuzzy_B(t)) for all transactions
    
    Args:
        fuzzified_df: Fuzzified DataFrame
        item_a: Column name for item A
        item_b: Column name for item B
    
    Returns:
        float: Support count of {A, B}
    """
    min_values = np.minimum(
        fuzzified_df[item_a].values,
        fuzzified_df[item_b].values
    )
    return float(np.sum(min_values))


def compute_confidence(support_ab, support_a):
    """
    Compute confidence of rule A→B.
    
    confidence(A→B) = support(A∧B) / support(A)
    
    Args:
        support_ab: Support of itemset {A, B}
        support_a: Support of item A
    
    Returns:
        float: Confidence value (0 to 1), or 0 if support_a is 0
    """
    if support_a == 0:
        return 0.0
    return support_ab / support_a


def mine_rules(fuzzified_df, min_support, min_confidence):
    """
    Steps 4-5: Mine all fuzzy association rules.
    
    1. Find large 1-itemsets (support >= min_support)
    2. Form all pairs (large 2-itemsets)
    3. For each pair, generate rules A→B and B→A
    4. Keep rules with confidence >= min_confidence
    
    Args:
        fuzzified_df: Fuzzified DataFrame
        min_support: Minimum support threshold
        min_confidence: Minimum confidence threshold (as fraction, e.g., 0.7 for 70%)
    
    Returns:
        list of dict: Each rule has keys:
            'lhs': left-hand side item (str)
            'rhs': right-hand side item (str)
            'support_lhs': support of LHS
            'support_rhs': support of RHS
            'support_rule': support of {LHS, RHS}
            'confidence': confidence value
    """
    # Step 4: Find large 1-itemsets
    large_items = find_large_1_itemsets(fuzzified_df, min_support)
    
    if len(large_items) < 2:
        return []
    
    # Compute support for each large item
    item_supports = {}
    for item in large_items:
        item_supports[item] = float(fuzzified_df[item].sum())
    
    # Step 5: Form large 2-itemsets and generate rules
    rules = []
    
    for item_a, item_b in combinations(large_items, 2):
        # Ensure items are from different attributes
        # (e.g., don't pair 'A_z' with 'A_o')
        attr_a = item_a.rsplit('_', 1)[0]
        attr_b = item_b.rsplit('_', 1)[0]
        
        if attr_a == attr_b:
            continue
        
        # Compute support of the pair
        support_ab = compute_rule_support(fuzzified_df, item_a, item_b)
        
        # Generate rule A→B
        conf_ab = compute_confidence(support_ab, item_supports[item_a])
        if conf_ab >= min_confidence:
            rules.append({
                'lhs': item_a,
                'rhs': item_b,
                'support_lhs': item_supports[item_a],
                'support_rhs': item_supports[item_b],
                'support_rule': support_ab,
                'confidence': conf_ab,
                'rule_str': f"{item_a} -> {item_b}"
            })
        
        # Generate rule B→A
        conf_ba = compute_confidence(support_ab, item_supports[item_b])
        if conf_ba >= min_confidence:
            rules.append({
                'lhs': item_b,
                'rhs': item_a,
                'support_lhs': item_supports[item_b],
                'support_rhs': item_supports[item_a],
                'support_rule': support_ab,
                'confidence': conf_ba,
                'rule_str': f"{item_b} -> {item_a}"
            })
    
    return rules


def select_sensitive_rules(rules, num_sensitive=8, random_seed=42):
    """
    Step 6: Mark sensitive rules.
    
    From paper: "Eight rules were randomly selected for hiding."
    
    Args:
        rules: List of all mined rules
        num_sensitive: Number of rules to mark as sensitive
        random_seed: Random seed for reproducibility
    
    Returns:
        list: Selected sensitive rules
    """
    rng = np.random.RandomState(random_seed)
    
    if len(rules) <= num_sensitive:
        return list(rules)
    
    indices = rng.choice(len(rules), size=num_sensitive, replace=False)
    sensitive = [rules[i] for i in sorted(indices)]
    
    return sensitive


def extract_target_items(sensitive_rules):
    """
    Extract the 'Target Item' for each sensitive rule (highest support).
    
    From paper: "The sensitive item having the highest support is selected 
    to reduce its fuzzy membership value."
    
    Args:
        sensitive_rules: List of sensitive rule dicts
    
    Returns:
        list: Sorted list of unique target attribute region names
    """
    targets = set()
    for rule in sensitive_rules:
        # Choose the item with the highest support count in the rule
        if rule['support_lhs'] >= rule['support_rhs']:
            targets.add(rule['lhs'])
        else:
            targets.add(rule['rhs'])
    return sorted(targets)


def extract_sensitive_items(sensitive_rules):
    """
    Extract unique attribute regions appearing in sensitive rules.
    """
    items = set()
    for rule in sensitive_rules:
        items.add(rule['lhs'])
        items.add(rule['rhs'])
    return sorted(items)


def build_sensitive_table(fuzzified_df, sensitive_items):
    """
    Build the table of items in critical rules (Table 5 in paper).
    
    Extract only the columns corresponding to items in sensitive rules.
    
    Args:
        fuzzified_df: Full fuzzified DataFrame
        sensitive_items: List of attribute region names in sensitive rules
    
    Returns:
        pd.DataFrame: Sub-table with only sensitive item columns
    """
    return fuzzified_df[sensitive_items].copy()
