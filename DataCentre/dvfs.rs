// Assume a list of available P-States, sorted by frequency/performance
let p_states: Vec<PState> = /* ... list of PStates ... */;
let current_load: f32 = 0.85; // Example current load
let current_p_state_index: usize = 5; // Index of the currently active state

// Function to decide the next P-State index
fn determine_next_state(load: f32, current_index: usize, states: &[PState]) -> usize {
    let num_states = states.len();
    
    // --- 1. Aggressive Increase (If utilization is high) ---
    if load > 0.95 {
        // Increase one step, ensuring we don't exceed max index
        return (current_index + 1).min(num_states - 1);
    }
    
    // --- 2. Conservative Decrease (If utilization is low) ---
    if load < 0.60 && current_index > 0 {
        // Decrease one step, ensuring we don't go below index 0
        return current_index - 1;
    }

    // --- 3. Stay Put ---
    return current_index;
}

// In a real loop, you would call this and then "apply" the new state
let next_index = determine_next_state(current_load, current_p_state_index, &p_states);
// Next state: PState { freq_mhz: 1800, voltage_mv: 950, power_watts: 200.0 }