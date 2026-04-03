"""
Steps 7-10: Genetic Algorithm for Sensitive Rule Hiding

From the paper:
- Encoding: Each transaction row (sensitive items only) = one chromosome
- Population size = number of transactions
- Generations = 60
- Mutation rate = 0.2
- Crossover rate = 0.6

Fitness of chromosome:
    f(Ci) = Σ(j=1 to n) [Xij / support(Aj)]

Selection: Roulette wheel

Crossover (paper's custom):
    For two regions ri, rj:
        if |value(ri) - value(rj)| > 0.5:
            swap(value(ri), value(rj))
            if value(ri) > value(rj):
                value(ri) = (value(ri) - value(rj)) - 0.5
            else:
                value(rj) = (value(rj) - value(ri)) - 0.5
            Update support values

Mutation (bit-flipping):
    if support > min_support:
        if any fuzzy value == 1.0: change to 0.0

Generation fitness:
    f(gi) = 0.5 * DifferenceFactor/100 + 0.5 * ModificationFactor
    DifferenceFactor = avg(old_conf - new_conf) for sensitive rules
    ModificationFactor = # modified regions / total # regions
"""
import numpy as np
import pandas as pd
import copy
from src.rule_mining import compute_rule_support, compute_confidence


def compute_chromosome_fitness(chromosome_values, support_values):
    """
    Evaluate fitness of a single chromosome (Step 7).
    
    f(Ci) = Σ(j=1 to n) [Xij / support(Aj)]
    
    Args:
        chromosome_values: Array of fuzzy values for this transaction (sensitive items)
        support_values: Array of support counts for each sensitive item
    
    Returns:
        float: Fitness value
    """
    fitness = 0.0
    for j in range(len(chromosome_values)):
        if support_values[j] > 0:
            fitness += chromosome_values[j] / support_values[j]
    return fitness


def roulette_wheel_selection(population, fitnesses):
    """
    Step 8: Roulette Wheel Selection.
    
    Select a chromosome proportional to its fitness.
    
    Args:
        population: 2D numpy array (n_chromosomes x n_genes)
        fitnesses: Array of fitness values
    
    Returns:
        int: Index of selected chromosome
    """
    total_fitness = np.sum(fitnesses)
    if total_fitness == 0:
        return np.random.randint(len(fitnesses))
    
    # Generate random number in [0, total_fitness)
    r = np.random.uniform(0, total_fitness)
    
    cumulative = 0.0
    for i in range(len(fitnesses)):
        cumulative += fitnesses[i]
        if cumulative >= r:
            return i
    
    return len(fitnesses) - 1


def apply_crossover(chromosome, sensitive_items, crossover_rate=0.6):
    """
    Step 9: Apply the paper's custom crossover.
    
    For two regions ri and rj in the chromosome:
        if |value(ri) - value(rj)| > 0.5:
            swap(value(ri), value(rj))
            if value(ri) > value(rj):
                value(ri) = (value(ri) - value(rj)) - 0.5
            else:
                value(rj) = (value(rj) - value(ri)) - 0.5
    
    Args:
        chromosome: Array of fuzzy values (will be modified in-place)
        sensitive_items: List of sensitive item names
        crossover_rate: Probability of crossover
    
    Returns:
        numpy array: Modified chromosome
    """
    child = chromosome.copy()
    n = len(child)
    
    if np.random.random() > crossover_rate or n < 2:
        return child
    
    # Select two random positions (regions) for crossover
    i, j = np.random.choice(n, size=2, replace=False)
    
    ri_val = child[i]
    rj_val = child[j]
    diff = abs(ri_val - rj_val)
    
    if diff > 0.5:
        # Swap the values first
        child[i], child[j] = child[j], child[i]
        
        # Then reduce the larger one
        if child[i] > child[j]:
            child[i] = max(0.0, (child[i] - child[j]) - 0.5)
        elif child[j] > child[i]:
            child[j] = max(0.0, (child[j] - child[i]) - 0.5)
        
        # Clamp to [0, 1]
        child[i] = min(1.0, max(0.0, round(child[i], 1)))
        child[j] = min(1.0, max(0.0, round(child[j], 1)))
    
    return child


def apply_mutation(chromosome, support_values, min_support, mutation_rate=0.2):
    """
    Step 10: Apply bit-flipping mutation.
    
    From paper:
        if support > min_support:
            if any fuzzy value is 1.0: change it to 0.0
    
    Args:
        chromosome: Array of fuzzy values (will be modified)
        support_values: Current support values for each item
        min_support: Minimum support threshold
        mutation_rate: Probability of mutation
    
    Returns:
        numpy array: Mutated chromosome
    """
    mutated = chromosome.copy()
    
    if np.random.random() > mutation_rate:
        return mutated
    
    for j in range(len(mutated)):
        if support_values[j] > min_support and mutated[j] == 1.0:
            mutated[j] = 0.0
            break  # Flip only one per mutation as in paper example
    
    return mutated


def compute_generation_fitness(sensitive_rules, fuzzified_df, original_fuzzified_df,
                                sensitive_items, total_attribute_regions):
    """
    Evaluate fitness of the entire generation (Step 10).
    
    f(gi) = 0.5 * DifferenceFactor/100 + 0.5 * ModificationFactor
    
    DifferenceFactor = avg(old_conf - new_conf) for all sensitive rules
    ModificationFactor = # modified attribute-regions / total attribute-regions
    
    Args:
        sensitive_rules: List of sensitive rule dicts
        fuzzified_df: Current (modified) fuzzified DataFrame
        original_fuzzified_df: Original fuzzified DataFrame
        sensitive_items: List of sensitive item column names
        total_attribute_regions: Total number of attribute regions (NS from paper)
    
    Returns:
        tuple: (generation_fitness, diff_factor, mod_factor, rule_diffs)
    """
    # Calculate difference factor
    diffs = []
    for rule in sensitive_rules:
        lhs = rule['lhs']
        rhs = rule['rhs']
        
        # Old confidence (from original data)
        old_support_ab = compute_rule_support(original_fuzzified_df, lhs, rhs)
        old_support_a = float(original_fuzzified_df[lhs].sum())
        old_conf = compute_confidence(old_support_ab, old_support_a)
        
        # New confidence (from modified data)
        new_support_ab = compute_rule_support(fuzzified_df, lhs, rhs)
        new_support_a = float(fuzzified_df[lhs].sum())
        new_conf = compute_confidence(new_support_ab, new_support_a)
        
        diff = (old_conf - new_conf) * 100  # Convert to percentage
        diffs.append(diff)
    
    diff_factor = np.mean(diffs) if diffs else 0.0
    
    # Calculate modification factor
    # Count how many attribute-region values changed
    modified_count = 0
    for item in sensitive_items:
        orig_vals = original_fuzzified_df[item].values
        curr_vals = fuzzified_df[item].values
        modified_count += np.sum(np.abs(orig_vals - curr_vals) > 1e-6)
    
    mod_factor = modified_count / total_attribute_regions if total_attribute_regions > 0 else 0.0
    
    # Generation fitness
    gen_fitness = 0.5 * (diff_factor / 100.0) + 0.5 * mod_factor
    
    return gen_fitness, diff_factor, mod_factor, diffs


def run_genetic_algorithm(fuzzified_df, sensitive_rules, sensitive_items,
                          min_support, min_confidence,
                          num_generations=60, crossover_rate=0.6,
                          mutation_rate=0.2, random_seed=42):
    """
    Run the complete Genetic Algorithm (Steps 7-10).
    
    From paper:
    - Population size = number of transactions
    - Select generation with MINIMUM fitness (least modification)
    - This generation's modifications are used for the final sanitized DB
    
    Args:
        fuzzified_df: Full fuzzified DataFrame
        sensitive_rules: List of sensitive rule dicts
        sensitive_items: List of sensitive item column names
        min_support: Minimum support threshold
        min_confidence: Minimum confidence threshold (fraction)
        num_generations: Number of GA generations (default 60)
        crossover_rate: Crossover probability (default 0.6)
        mutation_rate: Mutation probability (default 0.2)
        random_seed: For reproducibility
    
    Returns:
        tuple: (best_fuzzified_df, generation_stats)
            - best_fuzzified_df: Modified fuzzified DataFrame with minimum fitness
            - generation_stats: List of dicts with stats per generation
    """
    np.random.seed(random_seed)
    
    original_fuzzified_df = fuzzified_df.copy()
    n_transactions = len(fuzzified_df)
    n_items = len(sensitive_items)
    
    # Total attribute regions in the sensitive table
    # NS from paper = number of sensitive items * number of transactions
    total_attribute_regions = n_items * n_transactions
    
    # Extract sensitive items sub-table as working population
    population = fuzzified_df[sensitive_items].values.copy()
    
    best_generation = None
    best_fitness = float('inf')
    best_population = population.copy()
    
    generation_stats = []
    
    for gen in range(num_generations):
        # Compute support values for sensitive items
        support_values = np.sum(population, axis=0)
        
        # Step 7: Evaluate fitness of each chromosome
        fitnesses = np.array([
            compute_chromosome_fitness(population[i], support_values)
            for i in range(n_transactions)
        ])
        
        # Create new population via GA operators
        new_population = population.copy()
        
        # Step 8: Selection + Step 9: Crossover
        n_crossover = max(1, int(n_transactions * crossover_rate))
        for _ in range(n_crossover):
            # Select parent via roulette wheel
            parent_idx = roulette_wheel_selection(population, fitnesses)
            
            # Apply crossover to produce child
            child = apply_crossover(population[parent_idx], sensitive_items,
                                    crossover_rate=1.0)  # Already selected for crossover
            
            # Evaluate child fitness
            child_fitness = compute_chromosome_fitness(child, support_values)
            
            # If child is better (higher fitness = more modification potential)
            # then apply mutation and replace parent
            if child_fitness >= fitnesses[parent_idx]:
                # Step 10: Mutation
                child = apply_mutation(child, support_values, min_support,
                                       mutation_rate=mutation_rate)
                new_population[parent_idx] = child
        
        # Also apply standalone mutation to some chromosomes
        for i in range(n_transactions):
            if np.random.random() < mutation_rate:
                current_support = np.sum(new_population, axis=0)
                new_population[i] = apply_mutation(
                    new_population[i], current_support, min_support,
                    mutation_rate=1.0  # Already selected for mutation
                )
        
        population = new_population
        
        # Update the fuzzified_df with current population
        current_fuzzified = fuzzified_df.copy()
        for idx, item in enumerate(sensitive_items):
            current_fuzzified[item] = population[:, idx]
        
        # Evaluate generation fitness
        gen_fitness, diff_factor, mod_factor, rule_diffs = compute_generation_fitness(
            sensitive_rules, current_fuzzified, original_fuzzified_df,
            sensitive_items, total_attribute_regions
        )
        
        generation_stats.append({
            'generation': gen,
            'fitness': gen_fitness,
            'diff_factor': diff_factor,
            'mod_factor': mod_factor,
            'rule_diffs': rule_diffs
        })
        
        # Track generation with MINIMUM fitness (least modification)
        # Paper: "the generation with least fitness is defuzzified"
        if gen_fitness < best_fitness and gen_fitness > 0:
            best_fitness = gen_fitness
            best_generation = gen
            best_population = population.copy()
    
    # If no generation improved (all fitness = 0), use last generation
    if best_generation is None:
        best_population = population.copy()
        best_generation = num_generations - 1
    
    # Build the best fuzzified DataFrame
    best_fuzzified_df = fuzzified_df.copy()
    for idx, item in enumerate(sensitive_items):
        best_fuzzified_df[item] = best_population[:, idx]
    
    print(f"  [GA] Best generation: {best_generation} with fitness: {best_fitness:.6f}")
    
    return best_fuzzified_df, generation_stats
