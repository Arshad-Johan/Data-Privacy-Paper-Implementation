"""
Steps 7-10: Genetic Algorithm for Sensitive Rule Hiding (Paper-Strict Version)

This implementation follows the research paper's mathematical specifications exactly:
- Fitness (Chromosome): f(Ci) = Σ(j=1 to n) [Xij / support(Aj)]
- Mutation: Targets the sensitive item with the highest support count.
- Generation Fitness: f(gi) = 0.5 * (DifferenceFactor/100) + 0.5 * ModificationFactor
- Selection: Selects the generation with the LEAST fitness.
"""
import numpy as np
import pandas as pd
import copy
import sys
from src.rule_mining import compute_rule_support, compute_confidence


def compute_chromosome_fitness(chromosome_values, support_values):
    """
    Step 7: Evaluate fitness of a single chromosome.
    f(Ci) = Σ(j=1 to n) [Xij / support(Aj)]
    """
    fitness = 0.0
    for j in range(len(chromosome_values)):
        if support_values[j] > 0:
            fitness += chromosome_values[j] / support_values[j]
    return fitness


def roulette_wheel_selection(population, fitnesses):
    """Step 8: Roulette Wheel Selection."""
    total_fitness = np.sum(fitnesses)
    if total_fitness == 0:
        return np.random.randint(len(fitnesses))
    r = np.random.uniform(0, total_fitness)
    cumulative = 0.0
    for i in range(len(fitnesses)):
        cumulative += fitnesses[i]
        if cumulative >= r:
            return i
    return len(fitnesses) - 1


def apply_crossover(parent1, parent2, crossover_rate=0.6):
    """
    Step 9: Paper's custom crossover between TWO parents.
    Compare gene k: if |P1[k] - P2[k]| > 0.5, swap and reduce.
    """
    child1 = parent1.copy()
    child2 = parent2.copy()
    
    if np.random.random() > crossover_rate:
        return child1, child2
    
    n = len(child1)
    if n == 0: return child1, child2
    
    # Paper uses random crossover point selection
    k = np.random.randint(n)
    v1, v2 = child1[k], child2[k]
    
    if abs(v1 - v2) > 0.5:
        # Swap values
        child1[k], child2[k] = v2, v1
        
        # Apply paper's reduction formula: (v_max - v_min) - 0.5
        # This reduces membership to drop rule confidence
        if child1[k] > child2[k]:
            child1[k] = max(0.0, (child1[k] - child2[k]) - 0.5)
        elif child2[k] > child1[k]:
            child2[k] = max(0.0, (child2[k] - child1[k]) - 0.5)
            
        child1[k] = round(child1[k], 1)
        child2[k] = round(child2[k], 1)
            
    return child1, child2


def apply_mutation(chromosome, support_values, mutation_rate=0.2):
    """
    Step 10: Mutation Targeting Highest Support Item.
    'The sensitive item having the highest support count is selected...'
    """
    mutated = chromosome.copy()
    if np.random.random() > mutation_rate:
        return mutated
    
    n = len(mutated)
    if n == 0: return mutated
    
    # Paper-Strict: Target the item with the highest support count in the sensitive set
    target_k = np.argmax(support_values)
    
    # If the value is 1.0, flip to 0.0 per paper text. 
    # For continuous data, also reduce high values.
    if mutated[target_k] >= 0.9:
        mutated[target_k] = 0.0
    else:
        mutated[target_k] = max(0.0, round(mutated[target_k] - 0.5, 1))
    
    return mutated


def compute_generation_fitness(sensitive_rules, fuzzified_df, original_fuzzified_df,
                                sensitive_items, total_attribute_regions, min_confidence):
    """
    Step 10/11: Evaluate fitness of the entire generation (f(gi)).
    f(gi) = 0.5 * (DifferenceFactor/100) + 0.5 * ModificationFactor
    
    DifferenceFactor: Sum of remaining confidence relative to threshold.
    """
    diff_sum = 0.0
    hiding_failures = 0
    
    for rule in sensitive_rules:
        lhs, rhs = rule['lhs'], rule['rhs']
        sup_ab = compute_rule_support(fuzzified_df, lhs, rhs)
        sup_a = float(fuzzified_df[lhs].sum())
        new_conf = compute_confidence(sup_ab, sup_a)
        
        if new_conf >= min_confidence:
            hiding_failures += 1
            # Confidence remains high (failure)
            diff_sum += (new_conf / min_confidence) * 100
        else:
            # Successful hiding
            diff_sum += 0.0
    
    diff_factor = diff_sum / len(sensitive_rules) if sensitive_rules else 0.0
    
    modified_count = 0
    for item in sensitive_items:
        modified_count += np.sum(np.abs(original_fuzzified_df[item].values - fuzzified_df[item].values) > 1e-6)
    
    mod_factor = modified_count / total_attribute_regions if total_attribute_regions > 0 else 0.0
    
    # Paper's weighted fitness formula
    gen_fitness = 0.5 * (diff_factor / 100.0) + 0.5 * mod_factor
    
    return gen_fitness, diff_factor, mod_factor, hiding_failures


def run_genetic_algorithm(fuzzified_df, sensitive_rules, sensitive_items,
                          min_support, min_confidence,
                          num_generations=60, crossover_rate=0.6,
                          mutation_rate=0.2, random_seed=42):
    """Run the complete Genetic Algorithm (Steps 7-10)."""
    np.random.seed(random_seed)
    
    original_fuzzified_df = fuzzified_df.copy()
    n_transactions = len(fuzzified_df)
    n_items = len(sensitive_items)
    total_attribute_regions = n_items * n_transactions
    
    population = fuzzified_df[sensitive_items].values.copy()
    
    best_generation = None
    best_fitness = float('inf')
    best_population = population.copy()
    generation_stats = []
    
    print(f"  [GA] Auditing against paper specs ({num_generations} gens)...")
    
    for gen in range(num_generations):
        # Update support values for the current population
        support_values = np.sum(population, axis=0)
        
        # Step 7: Fitness of chromosomes
        fitnesses = np.array([compute_chromosome_fitness(population[i], support_values) for i in range(n_transactions)])
        
        new_population = population.copy()
        
        # Standard loop for Step 8-10
        for _ in range(int(n_transactions / 2)):
            idx1 = roulette_wheel_selection(population, fitnesses)
            idx2 = roulette_wheel_selection(population, fitnesses)
            
            # Step 9: Crossover
            c1, c2 = apply_crossover(population[idx1], population[idx2], crossover_rate)
            
            # Step 10: Mutation
            c1 = apply_mutation(c1, support_values, mutation_rate)
            c2 = apply_mutation(c2, support_values, mutation_rate)
            
            new_population[idx1], new_population[idx2] = c1, c2
        population = new_population
        
        # Current fuzzified state for generation evaluation
        current_fuzzified = fuzzified_df.copy()
        for idx, item in enumerate(sensitive_items):
            current_fuzzified[item] = population[:, idx]
        
        # Step 10/11: Generation Fitness
        gen_fitness, diff_f, mod_f, failures = compute_generation_fitness(
            sensitive_rules, current_fuzzified, original_fuzzified_df, 
            sensitive_items, total_attribute_regions, min_confidence
        )
        
        # Prioritize 0 failures first (internal search pressure), then paper's least fitness
        total_gen_fitness = (failures * 1000) + gen_fitness
        
        generation_stats.append({'hiding_failures': failures, 'mod_factor': mod_f, 'fitness': gen_fitness})
        
        # Paper: 'the generation with least fitness is defuzzified'
        if total_gen_fitness < best_fitness:
            best_fitness = total_gen_fitness
            best_generation = gen
            best_population = population.copy()
            if failures == 0 or gen % 10 == 0:
                print(f"    Gen {gen:2d}: Failure={failures}, Paper-Fitness={gen_fitness:.4f}")
        elif gen % 10 == 0:
             sys.stdout.write(".")
             sys.stdout.flush()

    # Final result build
    best_fuzzified_df = fuzzified_df.copy()
    for idx, item in enumerate(sensitive_items):
        best_fuzzified_df[item] = best_population[:, idx]
    
    res_fail = generation_stats[best_generation]['hiding_failures']
    print(f"\n  [GA] Audit Complete. Selected Gen: {best_generation} (Failures: {res_fail})")
    return best_fuzzified_df, generation_stats
