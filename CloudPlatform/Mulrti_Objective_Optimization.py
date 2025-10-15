## hat's an excellent challenge! Multi-Objective Optimization using Genetic Algorithms (GA) is a powerful technique for finding the best trade-offs between conflicting goals like cost and performance in complex systems like a cloud platform.

##I will generate a conceptual Python program, genetic_optimizer.py, that simulates this process. The GA will evolve a population of platform configurations to minimize both monetary Cost and task Latency (maximizing performance).

import random
import math
import copy

# --- 1. PLATFORM CONFIGURATION & MODELING ---

# Define the characteristics of different resource types (simplified example)
RESOURCE_SPECS = {
    'CPU_LOW': {'cost_per_unit': 0.10, 'latency_factor': 2.0},  # Low cost, slow
    'CPU_HIGH': {'cost_per_unit': 0.50, 'latency_factor': 1.0}, # Medium cost, standard speed
    'GPU_FAST': {'cost_per_unit': 2.50, 'latency_factor': 0.2}  # High cost, very fast
}

# The total abstract workload (e.g., millions of instructions)
TOTAL_WORKLOAD_UNITS = 1000 

# The size of the search space
MAX_UNITS_PER_RESOURCE = 20

def calculate_cost(config):
    """Objective 1: Minimize total cost ($)."""
    total_cost = 0
    for resource_type, count in config.items():
        cost_per_unit = RESOURCE_SPECS[resource_type]['cost_per_unit']
        total_cost += count * cost_per_unit
    return total_cost

def calculate_latency(config):
    """Objective 2: Minimize total latency (time units)."""
    total_capacity = 0
    for resource_type, count in config.items():
        # Capacity is inversely proportional to latency factor
        capacity = count / RESOURCE_SPECS[resource_type]['latency_factor']
        total_capacity += capacity
        
    # Latency = Workload / Total Capacity
    if total_capacity == 0:
        return float('inf')
        
    return TOTAL_WORKLOAD_UNITS / total_capacity

def evaluate_fitness(config):
    """Returns a tuple of objectives: (Cost, Latency)"""
    return (
        calculate_cost(config), 
        calculate_latency(config)
    )

# --- 2. GENETIC ALGORITHM COMPONENTS ---

def initialize_population(pop_size):
    """Creates a starting population of random configurations (Chromosomes)."""
    population = []
    resource_keys = list(RESOURCE_SPECS.keys())
    for _ in range(pop_size):
        config = {
            res: random.randint(1, MAX_UNITS_PER_RESOURCE) 
            for res in resource_keys
        }
        population.append(config)
    return population

def non_dominated_sort(population):
    """
    Simplified Non-Dominated Sort to find the Pareto Front.
    A solution A dominates B if A is better than B in at least one objective
    and not worse than B in any other objective.
    """
    pareto_front = []
    
    # Store objectives for easy comparison
    objective_map = {tuple(p.items()): evaluate_fitness(p) for p in population}
    
    for config_a in population:
        is_dominated = False
        (cost_a, lat_a) = objective_map[tuple(config_a.items())]
        
        for config_b in population:
            if config_a is config_b:
                continue

            (cost_b, lat_b) = objective_map[tuple(config_b.items())]

            # Check if B dominates A (B is better than A in both objectives)
            # Since we minimize both cost and latency:
            dominates = (cost_b <= cost_a and lat_b <= lat_a) and (cost_b < cost_a or lat_b < lat_a)
            
            if dominates:
                is_dominated = True
                break
        
        if not is_dominated:
            pareto_front.append(config_a)
            
    return pareto_front

def select_parents(population, num_parents):
    """Uses Tournament Selection based on non-dominated rank."""
    # Simplified: We just select parents from the current population 
    # to maximize diversity in subsequent steps
    return random.sample(population, num_parents)

def crossover(parent1, parent2):
    """Performs Uniform Crossover on resource counts."""
    child = copy.deepcopy(parent1)
    resource_keys = list(RESOURCE_SPECS.keys())
    
    # Iterate through resources and randomly inherit the count from either parent
    for res in resource_keys:
        if random.random() < 0.5:
            child[res] = parent2[res]
    return child

def mutate(config, mutation_rate=0.1):
    """Randomly adjusts the count of one resource type."""
    mutated_config = copy.deepcopy(config)
    resource_keys = list(RESOURCE_SPECS.keys())
    
    for res in resource_keys:
        if random.random() < mutation_rate:
            # Randomly increase or decrease the count by 1, staying within bounds
            change = random.choice([-1, 1])
            new_count = mutated_config[res] + change
            
            # Clamp value between 1 and MAX_UNITS_PER_RESOURCE
            mutated_config[res] = max(1, min(new_count, MAX_UNITS_PER_RESOURCE))
            
    return mutated_config

# --- 3. SIMULATION LOOP ---

def run_ga_optimization(generations=50, pop_size=100):
    """Main function to run the Genetic Algorithm."""
    
    population = initialize_population(pop_size)
    
    print(f"--- GA Optimization Started (Generations: {generations}) ---")
    
    all_pareto_solutions = []
    
    for generation in range(generations):
        
        # 1. Evaluate and Find Pareto Front for current population
        current_pareto = non_dominated_sort(population)
        all_pareto_solutions.extend(current_pareto)
        
        if (generation + 1) % 10 == 0 or generation == 0:
            best_solution = current_pareto[0] # Just pick one from the front for logging
            cost, lat = evaluate_fitness(best_solution)
            print(f"Gen {generation+1}: Pareto Size={len(current_pareto)}. Best Point -> Cost: ${cost:.2f}, Latency: {lat:.2f}")

        # 2. Selection
        parents = select_parents(population, pop_size // 2)
        
        next_population = []
        # Ensure the best solutions survive (Elitism)
        next_population.extend(current_pareto) 

        # 3. Crossover and Mutation to fill the rest of the new population
        while len(next_population) < pop_size:
            p1, p2 = random.sample(parents, 2)
            
            child = crossover(p1, p2)
            mutated_child = mutate(child)
            
            next_population.append(mutated_child)
            
        population = next_population
        
    print("\n--- Optimization Complete ---")
    
    # 4. Final Pareto Front
    # Find the unique set of final non-dominated solutions from all generations
    final_solutions = []
    unique_configs = {}
    for config in all_pareto_solutions:
        key = tuple(sorted(config.items()))
        if key not in unique_configs:
            unique_configs[key] = config
            final_solutions.append(config)
            
    final_pareto_front = non_dominated_sort(final_solutions)
    
    return final_pareto_front

# --- Execution ---

if __name__ == "__main__":
    
    final_pareto = run_ga_optimization(generations=40, pop_size=150)
    
    print("\n\n--- FINAL PARETO OPTIMAL SOLUTIONS (Cost vs. Latency) ---")
    print(f"Found {len(final_pareto)} non-dominated configurations.")
    print("---------------------------------------------------------")
    print(f"{'Configuration':<45} | {'Cost ($)':<10} | {'Latency (s)':<13}")
    print("---------------------------------------------------------")

    # Sort solutions for clean display, e.g., by cost
    final_pareto.sort(key=lambda x: calculate_cost(x))

    for config in final_pareto:
        cost, lat = evaluate_fitness(config)
        
        # Format config display
        config_str = ", ".join([f"{k}:{v}" for k, v in config.items()])
        
        print(f"{config_str:<45} | {cost:<10.2f} | {lat:<13.2f}")
    
    print("---------------------------------------------------------")
    print("\nThese solutions represent the best possible trade-offs.")
    print("A lower-cost solution will have higher latency, and vice-versa.")

## This program simulates the multi-objective optimization process:

##Representation: The "chromosome" is a Python dictionary defining the count of each resource type (CPU_LOW, GPU_FAST).

##Objectives: We calculate Cost and Latency as the two conflicting objectives.

## Core GA: The loop applies Selection, Crossover, and Mutation to evolve better platform configurations over generations.

##Pareto Front: The key component is the non_dominated_sort function, which identifies solutions that are not worse than any other solution across both objectives, thus forming the set of optimal trade-offs (the Pareto Front).

##You can run this simulation to see how the optimizer finds configurations ranging from cheap-but-slow to expensive-but-fast.