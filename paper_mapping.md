# Paper-to-Code Mapping Audit

This document maps each procedural step and mathematical formula from the research paper **"A New Method for Preserving Privacy in Quantitative Association Rules using Genetic Algorithm"** to its specific implementation in this codebase.

## 1. Architectural Flow (Section 3)

| Paper Step | Description | Implementation File | Function / Logic |
| :--- | :--- | :--- | :--- |
| **Step 1** | Clean Database (D → C) | [preprocessing.py](file:///d:/Sem%208/Data%20Privacy/Arshad-implementation/src/preprocessing.py) | `clean_data()` |
| **Step 2** | Fuzzification (C → F) | [fuzzification.py](file:///d:/Sem%208/Data%20Privacy/Arshad-implementation/src/fuzzification.py) | `fuzzify_database()` |
| **Step 3** | support count of fuzzy regions | [fuzzification.py](file:///d:/Sem%208/Data%20Privacy/Arshad-implementation/src/fuzzification.py) | `compute_support_counts()` |
| **Step 4** | Find large 1-itemsets | [rule_mining.py](file:///d:/Sem%208/Data%20Privacy/Arshad-implementation/src/rule_mining.py) | `find_large_1_itemsets()` |
| **Step 5** | Large 2-itemsets & Rule Mining | [rule_mining.py](file:///d:/Sem%208/Data%20Privacy/Arshad-implementation/src/rule_mining.py) | `mine_rules()` |
| **Step 6** | Select Sensitive Rules | [rule_mining.py](file:///d:/Sem%208/Data%20Privacy/Arshad-implementation/src/rule_mining.py) | `select_sensitive_rules()` |
| **Step 7** | Compute Chromosome Fitness | [genetic_algorithm.py](file:///d:/Sem%208/Data%20Privacy/Arshad-implementation/src/genetic_algorithm.py) | `compute_chromosome_fitness()` |
| **Step 8** | Roulette Wheel Selection | [genetic_algorithm.py](file:///d:/Sem%208/Data%20Privacy/Arshad-implementation/src/genetic_algorithm.py) | `roulette_wheel_selection()` |
| **Step 9** | Custom Crossover Operator | [genetic_algorithm.py](file:///d:/Sem%208/Data%20Privacy/Arshad-implementation/src/genetic_algorithm.py) | `apply_crossover()` |
| **Step 10** | Mutation Operator | [genetic_algorithm.py](file:///d:/Sem%208/Data%20Privacy/Arshad-implementation/src/genetic_algorithm.py) | `apply_mutation()` |
| **Step 11** | Defuzzify (F → D') | [defuzzification.py](file:///d:/Sem%208/Data%20Privacy/Arshad-implementation/src/defuzzification.py) | `defuzzify_database()` |
| **Steps 12-15** | Evaluation | [evaluation.py](file:///d:/Sem%208/Data%20Privacy/Arshad-implementation/src/evaluation.py) | `full_evaluation()` |

## 2. Mathematical Parity Audit

### Fuzzification (Equation 1)
Implemented in `triangular_membership()`. Uses the left-shoulder (Z), standard (O), and right-shoulder (B) configurations exactly as shown in Fig 1 of the paper.
- **Normalization Scale**: Continuous values are normalized to a 0-20 scale in `fuzzify_value()`.
- **Triangular Points**: (0,0,10) for Z; (0,10,20) for O; (10,20,20) for B.

### Rule Support & Confidence (Step 3/14)
- **Rule Support**: Uses `Σ min(fuzzy_A, fuzzy_B)` across all transactions.
- **Rule Confidence**: `support(A∧B) / support(A)`.
- Verified in `src/rule_mining.py`.

### GA Chromosome Fitness (Section 3.2.1)
The code implements the exact formula provided:
`f(Ci) = Σ(j=1 to n) [Xij / support(Aj)]`
- $X_{ij}$: fuzzy membership value of region $j$ in transaction $i$.
- $support(A_j)$: total support count of region $j$ across the dataset.

### Crossover Operator (Section 3.2.3)
Implements the conditional swap:
- If `|v_parent1 - v_parent2| > 0.5`:
  - `v_new = (v_max - v_min) - 0.5`
- This ensures values are reduced to drop the confidence below the min\_confidence threshold.

### Mutation Operator (Section 3.2.4)
Matches the paper description:
- **Target Selection**: Picks the sensitive item with the highest support count in the set.
- **Action**: If fuzzy membership is 1.0, it is changed to 0.0 to maximize hiding efficacy.

### Generation Selection (Section 3.2.5)
The generation with the **LEAST** fitness is selected for the final output.
- **Fitness Formula**: $f(g_i) = 0.5 \times (DifferenceFactor/100) + 0.5 \times ModificationFactor$.
- **Modification Factor**: Sum of modified attribute regions / total attribute regions ($NS$).
