"""
Defuzzification: F → D' (modified quantitative database)

From the paper:
- Uses centroid defuzzification method (Equation 2)
- X = Σ(xi * μ(xi)) / Σ(μ(xi))
  where xi = center point of the triangle for region i
  and μ(xi) = corresponding membership value in that region

Triangle centers (from Fig 1):
    Z region: center at 0 (peak)
    O region: center at 10 (peak)
    B region: center at 20 (peak)
"""
import numpy as np
import pandas as pd


def defuzzify_value(z_val, o_val, b_val):
    """
    Defuzzify a single attribute's 3 fuzzy region values back to a quantitative value.
    
    Uses centroid method (Equation 2):
        X = Σ(xi * μ(xi)) / Σ(μ(xi))
    
    Triangle centers: Z=0, O=10, B=20 (from Fig 1)
    
    Args:
        z_val: Membership value for Z (zero/low) region
        o_val: Membership value for O (one/medium) region
        b_val: Membership value for B (big/high) region
    
    Returns:
        float: Defuzzified value in [0, 20] scale
    """
    centers = np.array([0.0, 10.0, 20.0])
    memberships = np.array([z_val, o_val, b_val])
    
    total_membership = np.sum(memberships)
    
    if total_membership == 0:
        return 0.0
    
    # Centroid formula
    defuzzified = np.sum(centers * memberships) / total_membership
    
    return defuzzified


def defuzzify_database(fuzzified_df, original_attributes, attr_ranges):
    """
    Transform the modified fuzzified database back to quantitative values.
    
    Args:
        fuzzified_df: Modified fuzzified DataFrame with columns like 'attr_z', 'attr_o', 'attr_b'
        original_attributes: List of original attribute names
        attr_ranges: Dict mapping attribute name to (min, max) from fuzzification step
    
    Returns:
        pd.DataFrame: Defuzzified quantitative DataFrame D'
    """
    n_transactions = len(fuzzified_df)
    defuzzified_data = {}
    
    for attr in original_attributes:
        z_col = f"{attr}_z"
        o_col = f"{attr}_o"
        b_col = f"{attr}_b"
        
        values = []
        attr_min, attr_max = attr_ranges[attr]
        
        for i in range(n_transactions):
            z_val = fuzzified_df.iloc[i][z_col] if z_col in fuzzified_df.columns else 0.0
            o_val = fuzzified_df.iloc[i][o_col] if o_col in fuzzified_df.columns else 0.0
            b_val = fuzzified_df.iloc[i][b_col] if b_col in fuzzified_df.columns else 0.0
            
            # Defuzzify to [0, 20] scale
            defuzzified_normalized = defuzzify_value(z_val, o_val, b_val)
            
            # Denormalize back to original scale
            if attr_max == attr_min:
                original_value = attr_min
            else:
                original_value = attr_min + (defuzzified_normalized / 20.0) * (attr_max - attr_min)
            
            # Round to reasonable precision
            original_value = round(original_value, 2)
            
            values.append(original_value)
        
        defuzzified_data[attr] = values
    
    return pd.DataFrame(defuzzified_data)
