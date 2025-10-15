// N = number of items, W = capacity
let n = weights.len();
let w_max = capacity as usize;

// Initialize an (n + 1) x (w_max + 1) DP table with zeros
// dp_table[i][w] will store the max value using items 1..i with capacity w
let mut dp_table: Vec<Vec<u32>> = vec![vec![0; w_max + 1]; n + 1];

for i in 1..=n {
    // Get the current item's weight and value (using i-1 index for 0-based arrays)
    let current_weight = weights[i - 1] as usize;
    let current_value = values[i - 1];

    for w in 0..=w_max {
        // Case 1: Item i is *too heavy* for capacity w
        if current_weight > w {
            // Take the value from the previous item (don't include item i)
            dp_table[i][w] = dp_table[i - 1][w];
        } 
        // Case 2: Item i can fit
        else {
            // Option A: Value *without* item i
            let val_without = dp_table[i - 1][w];

            // Option B: Value *with* item i (value + max value from remaining capacity)
            let remaining_capacity = w - current_weight;
            let val_with = current_value + dp_table[i - 1][remaining_capacity];

            // Choose the maximum of the two options
            dp_table[i][w] = u32::max(val_without, val_with);
        }
    }
}
// The result is stored at the bottom-right corner of the table
// return dp_table[n][w_max];
