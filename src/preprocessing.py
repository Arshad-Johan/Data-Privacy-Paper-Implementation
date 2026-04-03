"""
Step 1: Data Cleaning (D → C)

From the paper:
- Replace unknown/missing values ('?') with 0
- Eliminate redundant (duplicate) records
- Select only quantitative attributes (drop ID and categorical columns)
"""
import pandas as pd
import numpy as np


def clean_breast_cancer(filepath):
    """
    Clean Wisconsin Breast Cancer dataset.
    
    The dataset has:
    - 1 ID attribute (drop)
    - 9 quantitative attributes (keep)
    - 1 categorical class attribute (drop)
    
    Returns:
        pd.DataFrame: Cleaned data with 9 quantitative columns
    """
    df = pd.read_csv(filepath)
    
    # Drop ID column and class column (keep only 9 quantitative attributes)
    quantitative_cols = [
        "clump_thickness", "uniformity_cell_size", "uniformity_cell_shape",
        "marginal_adhesion", "single_epithelial_cell_size", "bare_nuclei",
        "bland_chromatin", "normal_nucleoli", "mitoses"
    ]
    
    df = df[quantitative_cols].copy()
    
    # Replace '?' with 0 (as per paper: "substituting the unknown values by zero")
    df = df.replace('?', 0)
    
    # Convert all columns to numeric
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(float)
    
    # Remove duplicate records (as per paper: "eliminating the redundant records")
    df = df.drop_duplicates().reset_index(drop=True)
    
    return df


def clean_abalone(filepath):
    """
    Clean Abalone dataset.
    
    The dataset has:
    - 1 categorical attribute 'sex' (drop)
    - 7 continuous attributes + 1 integer attribute (keep)
    
    From paper: "Only the numerical attributes were considered for rule mining"
    
    Returns:
        pd.DataFrame: Cleaned data with 8 numerical columns
    """
    df = pd.read_csv(filepath)
    
    # Drop the categorical 'sex' column
    numerical_cols = [
        "length", "diameter", "height", "whole_weight",
        "shucked_weight", "viscera_weight", "shell_weight", "rings"
    ]
    
    df = df[numerical_cols].copy()
    
    # Replace any missing values with 0
    df = df.fillna(0)
    
    # Convert all to float
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(float)
    
    # Remove duplicates
    df = df.drop_duplicates().reset_index(drop=True)
    
    return df


def clean_data(filepath, dataset_type="breast_cancer"):
    """
    Main cleaning function.
    
    Args:
        filepath: Path to CSV file
        dataset_type: "breast_cancer" or "abalone"
    
    Returns:
        pd.DataFrame: Cleaned quantitative data
    """
    if dataset_type == "breast_cancer":
        return clean_breast_cancer(filepath)
    elif dataset_type == "abalone":
        return clean_abalone(filepath)
    else:
        raise ValueError(f"Unknown dataset type: {dataset_type}")
