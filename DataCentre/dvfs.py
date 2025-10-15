## Dynamic Voltage and Frequency Scaling (DVFS): Power management for GPUs; optimizes energy in Indian data centers. Python: Simulation via math libs.
## conceptual Python program that simulates the logic of a Dynamic Voltage and Frequency Scaling (DVFS) algorithm for power management, using mathematical models as suggested.

#This simulation demonstrates how a system scheduler would iterate through various operating frequency levels (P-States) to find the one that minimizes total energy consumption while still meeting a critical performance deadline.

#Dynamic Voltage and Frequency Scaling (DVFS) Simulation
#The simulation is based on the fundamental energy and performance relationships in a semiconductor device (like a GPU or CPU):

#Execution Time (T): Inversely proportional to frequency (f). (T∝1/f).

#Dynamic Power (P): Roughly proportional to the cube of the frequency (f 
#3
 #). (P∝f⋅V 
#2
 #, where V∝f).

##Total Energy (E): Power × Time. (E=P⋅T∝f 
##2
## ). ##
import math

# --- Simulation Parameters and Constants ---

# Define available Discrete Operating Points (Frequency in MHz)
# Typically defined by hardware (P-States). Voltages are implied.
FREQUENCY_LEVELS = [
    250,   # P-State 0 (Lowest Power)
    500,
    750,
    1000,
    1250,
    1500,  # P-State 5 (Highest Performance)
]

# Total amount of work to be performed (in millions of cycles or instructions)
WORKLOAD_CYCLES = 1000 

# The critical performance constraint: the maximum allowable time for the task (in seconds)
MAX_ALLOWED_TIME_SECONDS = 1.5 

# BASELINE for Power calculation: Power (in Watts) at the highest frequency
BASE_FREQUENCY = max(FREQUENCY_LEVELS)
BASE_POWER = 100.0  # Assumed power consumption at 1500 MHz (e.g., 100W)

# Power Model Constant (P = C * f^3): C = P_base / (f_base^3)
# This is derived from P_dynamic ~ V^2 * f, and V ~ f
C_POWER_MODEL = BASE_POWER / (BASE_FREQUENCY ** 3)


def calculate_metrics(frequency_mhz, workload_cycles):
    """
    Calculates the execution time, power, and total energy for a given frequency.

    Args:
        frequency_mhz (int): The GPU operating frequency in MHz.
        workload_cycles (int): The total required work in cycles.

    Returns:
        dict: Time, Power, and Energy metrics.
    """
    
    # 1. Calculate Execution Time (T = Workload / Frequency)
    # Time (seconds) = Cycles / (Frequency in Cycles/second)
    # T = WORKLOAD / (f * 1,000,000)
    time_seconds = workload_cycles / (frequency_mhz * 1_000_000)
    
    # 2. Calculate Dynamic Power (P proportional to f^3)
    # P = C * f^3
    power_watts = C_POWER_MODEL * (frequency_mhz ** 3)
    
    # 3. Calculate Total Energy (E = P * T)
    # Energy is measured in Joules (Watt-seconds)
    energy_joules = power_watts * time_seconds
    
    return {
        'frequency': frequency_mhz,
        'time': time_seconds,
        'power': power_watts,
        'energy': energy_joules
    }

def find_optimal_dvfs_level(frequencies, workload, max_time):
    """
    Simulates the DVFS algorithm to find the lowest energy operating point 
    that satisfies the maximum time constraint.
    """
    best_level = None
    min_energy = float('inf')
    
    print(f"--- DVFS Optimization Search ---")
    print(f"Goal: Minimize Energy (Joules) while T <= {max_time}s")
    print("-" * 60)
    print(f"{'Freq (MHz)':<10}{'Time (s)':<10}{'Power (W)':<10}{'Energy (J)':<10}{'Status':<20}")
    print("-" * 60)
    
    # Iterate through all available P-States (frequency levels)
    for freq in sorted(frequencies, reverse=True): # Start high for quick constraint check
        metrics = calculate_metrics(freq, workload)
        
        is_feasible = metrics['time'] <= max_time
        
        status = "TOO SLOW (Infeasible)"
        
        if is_feasible:
            # Feasible: Check if this is the new energy minimum
            status = "FEASIBLE"
            if metrics['energy'] < min_energy:
                min_energy = metrics['energy']
                best_level = metrics
                status = "OPTIMAL (New Min Energy)"
            
        print(f"{metrics['frequency']:<10}{metrics['time']:<10.3f}{metrics['power']:<10.2f}{metrics['energy']:<10.2f}{status:<20}")
        
    print("-" * 60)

    return best_level

# --- Execution ---

# 1. Run the optimization algorithm
optimal_settings = find_optimal_dvfs_level(
    FREQUENCY_LEVELS, 
    WORKLOAD_CYCLES, 
    MAX_ALLOWED_TIME_SECONDS
)

# 2. Display the final result
if optimal_settings:
    print("\n✅ Final DVFS Recommendation:")
    print(f"   Optimal Frequency: {optimal_settings['frequency']} MHz")
    print(f"   Execution Time:    {optimal_settings['time']:.3f} seconds (Meets target T <= {MAX_ALLOWED_TIME_SECONDS}s)")
    print(f"   Power Draw:        {optimal_settings['power']:.2f} Watts")
    print(f"   Minimum Energy:    {optimal_settings['energy']:.2f} Joules")
else:
    print("\n❌ No feasible DVFS level found. The task cannot be completed within the time limit even at max frequency.")

# Example of how much power is saved compared to running at max frequency
if optimal_settings and optimal_settings['frequency'] < BASE_FREQUENCY:
    max_freq_metrics = calculate_metrics(BASE_FREQUENCY, WORKLOAD_CYCLES)
    energy_saved = max_freq_metrics['energy'] - optimal_settings['energy']
    
    print(f"\n--- Energy Saving Analysis ---")
    print(f"Running at Max Frequency ({BASE_FREQUENCY}MHz) would consume: {max_freq_metrics['energy']:.2f} J")
    print(f"Energy Saved by DVFS: {energy_saved:.2f} Joules ({energy_saved / max_freq_metrics['energy'] * 100:.2f}%)")

## This program defines the energy-time trade-off mathematically and iterates through all possible operating frequencies (P-States) to select the configuration that achieves the lowest total energy consumption while respecting the given task deadline (max allowed time). This greedy search is the core of a simple DVFS policy.