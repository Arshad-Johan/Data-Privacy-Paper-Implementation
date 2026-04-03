"""
Step 2: Fuzzification (C → F)

From the paper:
- Uses triangular membership function (Equation 1)
- 3 fuzzy regions per attribute: Z (zero/low), O (one/medium), B (big/high)
- Triangles as shown in Fig 1: Z peaks at 0, O peaks at 10, B peaks at 20
  with x-axis from 0 to 20 (quantity scale)

The membership function for a triangle (a, b, c) is:
    μ(x) = 0           if x <= a or x >= c
    μ(x) = (x-a)/(b-a) if a < x <= b
    μ(x) = (c-x)/(c-b) if b < x < c
"""
import numpy as np
import pandas as pd


def triangular_membership(x, a, b, c):
    """
    Compute triangular membership function value.
    
    Args:
        x: Input value
        a: Left foot of triangle
        b: Peak of triangle
        c: Right foot of triangle
    
    Returns:
        float: Membership value in [0, 1]
    """
    if b == a:
        # Left-shoulder triangle (Z region)
        if x <= a:
            return 1.0
        elif x >= c:
            return 0.0
        else:
            return (c - x) / (c - a)
    elif c == b:
        # Right-shoulder triangle (B region)
        if x >= c:
            return 1.0
        elif x <= a:
            return 0.0
        else:
            return (x - a) / (c - a)
    else:
        # Standard triangle (O region)
        if x <= a or x >= c:
            return 0.0
        elif x <= b:
            return (x - a) / (b - a)
        else:
            return (c - x) / (c - b)


def fuzzify_value(value, attr_min, attr_max):
    """
    Fuzzify a single quantitative value into 3 regions (Z, O, B).
    
    The paper uses a scale of 0-20 in Fig 1.
    We normalize each attribute to [0, 20] based on its range,
    then apply the triangular membership functions.
    
    Triangle definitions (from Fig 1 of paper):
        Z (zero/low):    a=0,  b=0,  c=10  (left-shoulder)
        O (one/medium):  a=0,  b=10, c=20  (standard triangle)
        B (big/high):    a=10, b=20, c=20  (right-shoulder)
    
    Args:
        value: Raw quantitative value
        attr_min: Minimum value of the attribute
        attr_max: Maximum value of the attribute
    
    Returns:
        tuple: (z_value, o_value, b_value) membership values
    """
    # Normalize to [0, 20] scale as in Fig 1
    if attr_max == attr_min:
        normalized = 10.0  # Middle if no range
    else:
        normalized = ((value - attr_min) / (attr_max - attr_min)) * 20.0
    
    # Apply triangular membership functions from Fig 1
    z = triangular_membership(normalized, 0, 0, 10)    # Left-shoulder
    o = triangular_membership(normalized, 0, 10, 20)   # Standard triangle
    b = triangular_membership(normalized, 10, 20, 20)  # Right-shoulder
    
    # Round to 1 decimal place as in the paper's tables
    z = round(z, 1)
    o = round(o, 1)
    b = round(b, 1)
    
    return z, o, b


def fuzzify_database(cleaned_df):
    """
    Fuzzify the entire cleaned database.
    
    Each quantitative attribute is fuzzified into 3 regions (Z, O, B),
    resulting in 3 * num_attributes fuzzy columns.
    
    Args:
        cleaned_df: pd.DataFrame with quantitative attributes
    
    Returns:
        tuple: (fuzzified_df, attr_ranges)
            - fuzzified_df: DataFrame with columns like 'Attr_Z', 'Attr_O', 'Attr_B'
            - attr_ranges: dict mapping attribute name to (min, max)
    """
    n_transactions = len(cleaned_df)
    attributes = cleaned_df.columns.tolist()
    
    # Compute attribute ranges for normalization
    attr_ranges = {}
    for attr in attributes:
        attr_min = cleaned_df[attr].min()
        attr_max = cleaned_df[attr].max()
        attr_ranges[attr] = (attr_min, attr_max)
    
    # Build fuzzified data
    fuzzy_data = {}
    region_names = ['z', 'o', 'b']
    
    for attr in attributes:
        attr_min, attr_max = attr_ranges[attr]
        for region_idx, region in enumerate(region_names):
            col_name = f"{attr}_{region}"
            values = []
            for i in range(n_transactions):
                raw_value = cleaned_df.iloc[i][attr]
                z, o, b = fuzzify_value(raw_value, attr_min, attr_max)
                values.append([z, o, b][region_idx])
            fuzzy_data[col_name] = values
    
    fuzzified_df = pd.DataFrame(fuzzy_data)
    
    return fuzzified_df, attr_ranges


def get_region_names(attributes):
    """
    Generate fuzzy region column names for given attributes.
    
    Args:
        attributes: List of attribute names
    
    Returns:
        list: Column names like ['A_z', 'A_o', 'A_b', 'B_z', ...]
    """
    regions = []
    for attr in attributes:
        for r in ['z', 'o', 'b']:
            regions.append(f"{attr}_{r}")
    return regions


def compute_support_counts(fuzzified_df):
    """
    Step 3: Calculate support count of each attribute region.
    
    Support count = sum of fuzzy values across all transactions.
    
    Args:
        fuzzified_df: Fuzzified DataFrame
    
    Returns:
        pd.Series: Support count for each fuzzy region
    """
    return fuzzified_df.sum(axis=0)
