## Knapsack Variants: 
# For resource assignment 
# (e.g., assigning RAM/CPU to tasks); handles constrained storage in STaaS. 
# Python: Yes, dynamic programming with memoization.
def knapsack_dp_memo(capacity, weights, values):
    """
    Solves the 0/1 Knapsack Problem using recursive Dynamic Programming
    with Memoization.

    Args:
        capacity (int): The maximum weight the knapsack can hold (e.g., total RAM).
        weights (list): A list of item weights (e.g., RAM required by each task).
        values (list): A list of item values (e.g., priority/utility of each task).

    Returns:
        int: The maximum value that can be achieved.
    """
    n = len(weights)
    # Memoization table: stores (item_index, remaining_capacity) -> max_value
    memo = {}

    def solve_knapsack(index, current_capacity):
        # Base Case 1: All items have been considered
        if index == n:
            return 0
        
        # Base Case 2: Memo check (result already computed)
        if (index, current_capacity) in memo:
            return memo[(index, current_capacity)]

        # --- Decision Process for the current item ---
        current_weight = weights[index]
        current_value = values[index]

        # Option A: Exclude the current item
        # We move to the next item, capacity remains the same
        value_excluding = solve_knapsack(index + 1, current_capacity)

        # Option B: Include the current item (only if it fits)
        value_including = 0
        if current_weight <= current_capacity:
            # Value is current item's value + result of solving the rest 
            # with reduced capacity
            value_including = current_value + solve_knapsack(
                index + 1, 
                current_capacity - current_weight
            )

        # The maximum value is the best of the two options
        max_value = max(value_excluding, value_including)
        
        # Store result in memoization table before returning
        memo[(index, current_capacity)] = max_value
        
        return max_value

    # Start the recursion from the first item (index 0) and full capacity
    return solve_knapsack(0, capacity)

# --- Example Usage (Assigning Tasks to a Server) ---
# Resources (Weights) - e.g., RAM in GB required by task
task_weights = [10, 20, 30] 
# Priority/Utility (Values) - e.g., business value
task_values = [60, 100, 120] 
# Total available capacity (RAM in GB on server)
server_capacity = 50 

# Run the algorithm
max_utility = knapsack_dp_memo(server_capacity, task_weights, task_values)

print(f"Server Capacity (RAM): {server_capacity} GB")
print(f"Tasks: Weights={task_weights}, Values={task_values}")
print(f"Maximum Total Utility/Value Achievable: {max_utility}") 
# Result: 220 (by picking Task 1 (20GB, 100) and Task 2 (30GB, 120))
# The 10GB task is skipped to accommodate the two larger, more valuable ones.