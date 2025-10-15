## Threshold-based Auto-Scaling: Reactive resource adjustment for PaaS workloads; scales pods on demand. Python: Yes, simple if-else with monitoring data.
## Threshold-based Auto-Scaling: Reactive resource adjustment for PaaS workloads; scales pods on demand. Python: Yes, simple if-else with monitoring data. python program for this algorithm?



##This program simulates a Threshold-based Auto-Scaling policy, which is commonly used in Platform-as-a-Service (PaaS) environments (like Kubernetes HPA) to manage resources (pods/instances) reactively based on a simple metric like CPU utilization.

##The core of the algorithm is a straightforward if-else structure that checks the current metric against defined upper and lower boundaries.

import time
import random

# --- Auto-Scaling Policy Configuration ---

# Thresholds are in percentage (0-100)
SCALE_UP_THRESHOLD = 75  # If CPU utilization exceeds this, scale up
SCALE_DOWN_THRESHOLD = 25 # If CPU utilization falls below this, scale down

# Resource Limits
MAX_REPLICAS = 10      # Maximum number of instances (to control cost/capacity)
MIN_REPLICAS = 2       # Minimum number of instances (to handle baseline load)

# Scaling Step
SCALE_STEP = 2         # Number of replicas to add or remove in one operation
COOLDOWN_PERIOD = 3    # Cooldown period (seconds) after a scale action


def auto_scale(current_replicas, cpu_utilization):
    """
    The core threshold-based auto-scaling algorithm.

    Args:
        current_replicas (int): The number of instances currently running.
        cpu_utilization (int): The measured CPU utilization percentage.

    Returns:
        int: The recommended new number of replicas.
    """
    
    recommended_replicas = current_replicas
    action_taken = None

    print(f"\n[Monitor] Current Replicas: {current_replicas}, CPU Utilization: {cpu_utilization}%")

    # --- 1. SCALE UP LOGIC ---
    if cpu_utilization > SCALE_UP_THRESHOLD:
        if current_replicas < MAX_REPLICAS:
            # Calculate new replicas, ensuring we don't exceed the maximum limit
            new_replicas = min(current_replicas + SCALE_STEP, MAX_REPLICAS)
            action_taken = f"SCALE UP from {current_replicas} to {new_replicas}"
            recommended_replicas = new_replicas
        else:
            action_taken = "NO ACTION (MAX capacity reached)"

    # --- 2. SCALE DOWN LOGIC ---
    elif cpu_utilization < SCALE_DOWN_THRESHOLD:
        if current_replicas > MIN_REPLICAS:
            # Calculate new replicas, ensuring we don't go below the minimum limit
            new_replicas = max(current_replicas - SCALE_STEP, MIN_REPLICAS)
            action_taken = f"SCALE DOWN from {current_replicas} to {new_replicas}"
            recommended_replicas = new_replicas
        else:
            action_taken = "NO ACTION (MIN capacity reached)"

    # --- 3. DO NOTHING LOGIC ---
    else:
        action_taken = "NO ACTION (Within operating range)"
    
    print(f"  [Policy] Thresholds ({SCALE_DOWN_THRESHOLD}%-{SCALE_UP_THRESHOLD}%). Result: {action_taken}")
    
    return recommended_replicas


def simulate_workload():
    """
    Simulates a sequence of workload monitoring metrics over time.
    """
    # Scenario: Low initial load, sudden spike, steady high load, then gradual drop
    workload_metrics = [
        # Initial Calm
        20, 22, 24, 
        # Sudden Spike (Triggers Scale Up)
        85, 90, 80, 
        # High Load (Holds steady)
        70, 68, 72, 
        # Gradual Drop (Triggers Scale Down Cooldown)
        50, 40, 30, 
        # Low Load (Triggers Scale Down)
        15, 18
    ]
    
    current_replicas = MIN_REPLICAS
    last_scale_time = 0
    
    print("--- Auto-Scaling Simulation Started ---")
    print(f"Initial Replicas: {MIN_REPLICAS}")
    print(f"Limits: Min={MIN_REPLICAS}, Max={MAX_REPLICAS}")
    print("-" * 35)

    for step, cpu in enumerate(workload_metrics):
        current_time = step # Time unit is the step index for simplicity
        
        # Cooldown check: Prevents thrashing (rapid scaling up and down)
        if current_time - last_scale_time < COOLDOWN_PERIOD and last_scale_time != 0:
            print(f"[Cooldown] Skipping step {step} due to active {COOLDOWN_PERIOD}s cooldown.")
            continue # Skip processing this monitoring step

        # Run the scaling algorithm
        new_replicas = auto_scale(current_replicas, cpu)
        
        # If a scaling action was taken, update state and cooldown timer
        if new_replicas != current_replicas:
            current_replicas = new_replicas
            last_scale_time = current_time
            print(f"  [ACT] Scaling completed. New replica count: {current_replicas}.")
            
        print("-" * 35)
        # time.sleep(1) # In a real system, we would wait here

    print("\n--- Simulation Complete ---")


if __name__ == "__main__":
    simulate_workload()
##
##Summary of the Program
##Policy Configuration: Sets the fixed parameters (SCALE_UP_THRESHOLD, MAX\_REPLICAS, etc.) that define the scaling behavior.

##auto_scale Function: This is the core algorithm. It checks the cpu_utilization against the defined thresholds and calculates the required new_replicas, respecting the MIN and MAX bounds.

##Cooldown Logic: The simulation loop includes a simple check to enforce a COOLDOWN_PERIOD after any scaling event. This is vital in production to prevent "thrashing," where the system rapidly scales up and down in response to momentary metric fluctuations.

##Simulation: The simulate_workload function demonstrates how the replica count changes over time as the simulated workload (CPU utilization) increases and decreases.