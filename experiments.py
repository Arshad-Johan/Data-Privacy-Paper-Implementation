"""
Experiments: Reproduce Figures 2-6 and Table 12 from the paper.

"A New Method for Preserving Privacy in Quantitative Association Rules 
 using Genetic Algorithm"

Figures:
    Fig 2: Number of rules under different minimum confidence
    Fig 3: Number of rules generated for two datasets (varying transactions)
    Fig 4: Ghost rules when hiding 8 rules (varying transactions)
    Fig 5: Lost rules when hiding 8 rules (varying transactions)
    Fig 6: Lost rules and ghost rules for abalone full dataset
    Table 12: Number of entries modified for total entries
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend

from main import run_pipeline

# Ensure output directory exists
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# ─────────────────────────────────────────────────────────────
# Style configuration for publication-quality plots
# ─────────────────────────────────────────────────────────────
plt.rcParams.update({
    'figure.figsize': (10, 6),
    'font.size': 12,
    'font.family': 'serif',
    'axes.grid': True,
    'grid.alpha': 0.3,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

COLORS = {
    'total_rules': '#2196F3',
    'hidden_rules': '#F44336',
    'sensitive': '#FF9800',
    'lost': '#9C27B0',
    'ghost': '#4CAF50',
    'dataset1': '#2196F3',
    'dataset2': '#F44336',
}

MARKERS = ['o', 's', '^', 'D', 'v', '<', '>', 'p']


def experiment_figure2():
    """
    Fig 2: Number of rules under different minimum confidence.
    
    From paper: "Figure 2 shows the number of generated rules and hidden rules 
    for varying confidence of 50, 60, 70, 80, 90 and the corresponding 
    support of 50, 100, 150, 200, 300."
    
    Uses breast cancer dataset.
    """
    print("\n" + "=" * 70)
    print("  EXPERIMENT: Figure 2 - Rules vs Minimum Confidence")
    print("=" * 70)
    
    bc_path = os.path.join(DATA_DIR, "breast_cancer.csv")
    
    support_values = [50, 100, 150, 200, 300]
    confidence_values = [0.50, 0.60, 0.70, 0.80, 0.90]
    
    # We'll plot total rules and hidden rules for each support level
    # across different confidence values
    fig, ax = plt.subplots(figsize=(12, 7))
    
    all_total_rules = []
    all_hidden_rules = []
    
    for conf in confidence_values:
        total_rules_row = []
        hidden_rules_row = []
        
        for sup in support_values:
            print(f"  Running: support={sup}, confidence={conf*100:.0f}%")
            results = run_pipeline(
                bc_path, "breast_cancer",
                min_support=sup, min_confidence=conf,
                num_transactions=None,
                num_generations=60, verbose=False
            )
            total_rules_row.append(results['evaluation']['original_rule_count'] 
                                   if results['evaluation'] else 0)
            hidden_rules_row.append(results['evaluation']['hidden_rule_count'] 
                                    if results['evaluation'] else 0)
        
        all_total_rules.append(total_rules_row)
        all_hidden_rules.append(hidden_rules_row)
    
    # Plot
    x = np.arange(len(support_values))
    width = 0.08
    
    for i, conf in enumerate(confidence_values):
        offset = (i - len(confidence_values)/2) * width
        bars1 = ax.bar(x + offset - width/2, all_total_rules[i], width, 
                       label=f'Total Rules (conf={conf*100:.0f}%)', alpha=0.7)
        bars2 = ax.bar(x + offset + width/2, all_hidden_rules[i], width,
                       label=f'Hidden Rules (conf={conf*100:.0f}%)', alpha=0.7)
    
    ax.set_xlabel('Minimum Support', fontsize=14)
    ax.set_ylabel('Number of Rules', fontsize=14)
    ax.set_title('Figure 2: Number of Rules under Different Minimum Confidence', fontsize=15)
    ax.set_xticks(x)
    ax.set_xticklabels(support_values)
    ax.legend(fontsize=9, ncol=2, loc='upper right')
    
    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, "figure_2_rules_vs_confidence.png")
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [SAVED] {filepath}")


def experiment_figure3():
    """
    Fig 3: Number of rules generated for two datasets (varying transactions).
    
    From paper: "the number of rules and the interesting rules for varying 
    number of transactions from abalone(dataset1) and breast cancer(dataset2)"
    
    Transaction counts: 100, 200, 300, 400, 500, 600, 700
    """
    print("\n" + "=" * 70)
    print("  EXPERIMENT: Figure 3 - Rules for Two Datasets")
    print("=" * 70)
    
    bc_path = os.path.join(DATA_DIR, "breast_cancer.csv")
    ab_path = os.path.join(DATA_DIR, "abalone.csv")
    
    transaction_counts = [100, 200, 300, 400, 500, 600, 700]
    
    # Dataset 1: Abalone (min_support=30, min_confidence=60%)
    ab_total = []
    ab_sensitive = []
    
    for n_trans in transaction_counts:
        print(f"  Abalone: {n_trans} transactions")
        results = run_pipeline(
            ab_path, "abalone",
            min_support=30, min_confidence=0.6,
            num_transactions=n_trans,
            num_generations=60, verbose=False
        )
        ab_total.append(len(results['original_rules']))
        ab_sensitive.append(len(results['sensitive_rules']))
    
    # Dataset 2: Breast Cancer (min_support=2.3, min_confidence=70%)
    bc_total = []
    bc_sensitive = []
    
    for n_trans in transaction_counts:
        print(f"  Breast Cancer: {n_trans} transactions")
        results = run_pipeline(
            bc_path, "breast_cancer",
            min_support=2.3, min_confidence=0.7,
            num_transactions=n_trans,
            num_generations=60, verbose=False
        )
        bc_total.append(len(results['original_rules']))
        bc_sensitive.append(len(results['sensitive_rules']))
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 7))
    
    ax.plot(transaction_counts, ab_total, 'o-', color=COLORS['dataset1'],
            label='Total Rules in Dataset1 (Abalone)', linewidth=2, markersize=8)
    ax.plot(transaction_counts, ab_sensitive, 's--', color=COLORS['dataset1'],
            label='Sensitive Rules in Dataset1', linewidth=2, markersize=8)
    ax.plot(transaction_counts, bc_total, 'o-', color=COLORS['dataset2'],
            label='Total Rules in Dataset2 (Breast Cancer)', linewidth=2, markersize=8)
    ax.plot(transaction_counts, bc_sensitive, 's--', color=COLORS['dataset2'],
            label='Sensitive Rules in Dataset2', linewidth=2, markersize=8)
    
    ax.set_xlabel('Number of Transactions', fontsize=14)
    ax.set_ylabel('Number of Rules', fontsize=14)
    ax.set_title('Figure 3: Number of Rules Generated for Two Datasets', fontsize=15)
    ax.legend(fontsize=11)
    
    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, "figure_3_rules_two_datasets.png")
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [SAVED] {filepath}")


def experiment_figure4():
    """
    Fig 4: Number of new rules (ghost rules) generated when hiding 8 rules.
    
    Transaction counts: 100, 200, 300, 400, 500, 600, 700
    Both datasets.
    """
    print("\n" + "=" * 70)
    print("  EXPERIMENT: Figure 4 - Ghost Rules")
    print("=" * 70)
    
    bc_path = os.path.join(DATA_DIR, "breast_cancer.csv")
    ab_path = os.path.join(DATA_DIR, "abalone.csv")
    
    transaction_counts = [100, 200, 300, 400, 500, 600, 700]
    
    ab_ghost = []
    bc_ghost = []
    
    for n_trans in transaction_counts:
        print(f"  Ghost rules: {n_trans} transactions")
        
        # Abalone
        results = run_pipeline(
            ab_path, "abalone",
            min_support=30, min_confidence=0.6,
            num_transactions=n_trans,
            num_generations=60, verbose=False
        )
        ab_ghost.append(results['evaluation']['ghost_rule_count'] 
                       if results['evaluation'] else 0)
        
        # Breast Cancer
        results = run_pipeline(
            bc_path, "breast_cancer",
            min_support=2.3, min_confidence=0.7,
            num_transactions=n_trans,
            num_generations=60, verbose=False
        )
        bc_ghost.append(results['evaluation']['ghost_rule_count'] 
                       if results['evaluation'] else 0)
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 7))
    
    ax.plot(transaction_counts, ab_ghost, 'o-', color=COLORS['dataset1'],
            label='New Rules in Dataset1 (Abalone)', linewidth=2, markersize=8)
    ax.plot(transaction_counts, bc_ghost, 's-', color=COLORS['dataset2'],
            label='New Rules in Dataset2 (Breast Cancer)', linewidth=2, markersize=8)
    
    ax.set_xlabel('Number of Transactions', fontsize=14)
    ax.set_ylabel('No. of New Rules Generated', fontsize=14)
    ax.set_title('Figure 4: Ghost Rules When Hiding 8 Rules', fontsize=15)
    ax.legend(fontsize=11)
    
    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, "figure_4_ghost_rules.png")
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [SAVED] {filepath}")


def experiment_figure5():
    """
    Fig 5: Number of rules lost when hiding 8 rules.
    
    Transaction counts: 100, 200, 300, 400, 500, 600, 700
    Both datasets.
    """
    print("\n" + "=" * 70)
    print("  EXPERIMENT: Figure 5 - Lost Rules")
    print("=" * 70)
    
    bc_path = os.path.join(DATA_DIR, "breast_cancer.csv")
    ab_path = os.path.join(DATA_DIR, "abalone.csv")
    
    transaction_counts = [100, 200, 300, 400, 500, 600, 700]
    
    ab_lost = []
    bc_lost = []
    
    for n_trans in transaction_counts:
        print(f"  Lost rules: {n_trans} transactions")
        
        # Abalone
        results = run_pipeline(
            ab_path, "abalone",
            min_support=30, min_confidence=0.6,
            num_transactions=n_trans,
            num_generations=60, verbose=False
        )
        ab_lost.append(results['evaluation']['lost_rule_count'] 
                      if results['evaluation'] else 0)
        
        # Breast Cancer
        results = run_pipeline(
            bc_path, "breast_cancer",
            min_support=2.3, min_confidence=0.7,
            num_transactions=n_trans,
            num_generations=60, verbose=False
        )
        bc_lost.append(results['evaluation']['lost_rule_count'] 
                      if results['evaluation'] else 0)
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 7))
    
    ax.plot(transaction_counts, ab_lost, 'o-', color=COLORS['dataset1'],
            label='Lost Rules for Dataset1 (Abalone)', linewidth=2, markersize=8)
    ax.plot(transaction_counts, bc_lost, 's-', color=COLORS['dataset2'],
            label='Lost Rules for Dataset2 (Breast Cancer)', linewidth=2, markersize=8)
    
    ax.set_xlabel('Number of Transactions', fontsize=14)
    ax.set_ylabel('No. of Lost Rules', fontsize=14)
    ax.set_title('Figure 5: Lost Rules When Hiding 8 Rules', fontsize=15)
    ax.legend(fontsize=11)
    
    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, "figure_5_lost_rules.png")
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [SAVED] {filepath}")


def experiment_figure6():
    """
    Fig 6: Lost rules and ghost rules for abalone (full dataset).
    
    From paper: Transactions 1000, 2000, 3000, 4177
    """
    print("\n" + "=" * 70)
    print("  EXPERIMENT: Figure 6 - Lost & Ghost Rules (Abalone Full)")
    print("=" * 70)
    
    ab_path = os.path.join(DATA_DIR, "abalone.csv")
    
    transaction_counts = [1000, 2000, 3000, 4177]
    
    lost_rules = []
    ghost_rules = []
    
    for n_trans in transaction_counts:
        print(f"  Abalone full: {n_trans} transactions")
        results = run_pipeline(
            ab_path, "abalone",
            min_support=30, min_confidence=0.6,
            num_transactions=n_trans,
            num_generations=60, verbose=False
        )
        lost_rules.append(results['evaluation']['lost_rule_count'] 
                         if results['evaluation'] else 0)
        ghost_rules.append(results['evaluation']['ghost_rule_count'] 
                          if results['evaluation'] else 0)
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 7))
    
    ax.plot(transaction_counts, lost_rules, 'o-', color=COLORS['lost'],
            label='Lost Rules', linewidth=2, markersize=8)
    ax.plot(transaction_counts, ghost_rules, 's-', color=COLORS['ghost'],
            label='Ghost Rules', linewidth=2, markersize=8)
    
    ax.set_xlabel('Number of Transactions', fontsize=14)
    ax.set_ylabel('No. of Rules', fontsize=14)
    ax.set_title('Figure 6: Lost Rules and Ghost Rules (Abalone)', fontsize=15)
    ax.legend(fontsize=11)
    
    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, "figure_6_lost_ghost_abalone.png")
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [SAVED] {filepath}")


def experiment_table12():
    """
    Table 12: Number of entries modified for total number of entries.
    
    Transaction counts: 100, 200, 300, 400, 500, 600, 700
    Both datasets.
    """
    print("\n" + "=" * 70)
    print("  EXPERIMENT: Table 12 - Modified Entries")
    print("=" * 70)
    
    bc_path = os.path.join(DATA_DIR, "breast_cancer.csv")
    ab_path = os.path.join(DATA_DIR, "abalone.csv")
    
    transaction_counts = [100, 200, 300, 400, 500, 600, 700]
    
    table_data = []
    
    for n_trans in transaction_counts:
        print(f"  Modified entries: {n_trans} transactions")
        
        # Abalone (Dataset 1) - 8 numerical attributes
        results_ab = run_pipeline(
            ab_path, "abalone",
            min_support=30, min_confidence=0.6,
            num_transactions=n_trans,
            num_generations=60, verbose=False
        )
        
        # Breast Cancer (Dataset 2) - 9 quantitative attributes
        results_bc = run_pipeline(
            bc_path, "breast_cancer",
            min_support=2.3, min_confidence=0.7,
            num_transactions=n_trans,
            num_generations=60, verbose=False
        )
        
        table_data.append({
            'No. of Transactions': n_trans,
            'Dataset1 Total Entries': results_ab['total_entries'],
            'Dataset1 Modified Entries': results_ab['modified_entries'],
            'Dataset2 Total Entries': results_bc['total_entries'],
            'Dataset2 Modified Entries': results_bc['modified_entries'],
        })
    
    # Print table
    df = pd.DataFrame(table_data)
    print("\n  Table 12: Number of entries modified for total number of entries")
    print("  " + "=" * 90)
    print(f"  {'Trans':>6} | {'Dataset1 Total':>14} | {'Dataset1 Modified':>17} | "
          f"{'Dataset2 Total':>14} | {'Dataset2 Modified':>17}")
    print("  " + "-" * 90)
    for _, row in df.iterrows():
        print(f"  {row['No. of Transactions']:>6} | {row['Dataset1 Total Entries']:>14} | "
              f"{row['Dataset1 Modified Entries']:>17} | {row['Dataset2 Total Entries']:>14} | "
              f"{row['Dataset2 Modified Entries']:>17}")
    print("  " + "=" * 90)
    
    # Save to CSV
    filepath = os.path.join(OUTPUT_DIR, "table_12_modified_entries.csv")
    df.to_csv(filepath, index=False)
    print(f"\n  [SAVED] {filepath}")
    
    return df


def run_all_experiments():
    """Run all experiments to reproduce paper results."""
    # Download datasets
    from data.download_data import download_all
    download_all()
    
    print("\n" + "#" * 70)
    print("#  REPRODUCING ALL EXPERIMENTAL RESULTS")
    print("#  Paper: Privacy Preserving Fuzzy Association Rules using GA")
    print("#" * 70)
    
    experiment_figure2()
    experiment_figure3()
    experiment_figure4()
    experiment_figure5()
    experiment_figure6()
    experiment_table12()
    
    print("\n" + "#" * 70)
    print(f"#  ALL EXPERIMENTS COMPLETE")
    print(f"#  Output saved to: {OUTPUT_DIR}")
    print("#" * 70)


if __name__ == "__main__":
    run_all_experiments()
