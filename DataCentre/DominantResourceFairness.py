## Dominant Resource Fairness (DRF): Ensures equitable multi-resource sharing (CPU/GPU/memory); 
# prevents starvation in data centers. Python: Yes, priority queues via heapq.

import heapq

# 1. Cluster Capacity Definition (Total Resources)
CLUSTER_CAPACITY = {
    'cpu': 100.0,  # Total available CPU units
    'gpu': 10.0,   # Total available GPUs
    'mem': 1024.0  # Total available Memory (GB)
}

class User:
    """Represents a user in the data center, tracking their allocations."""
    def __init__(self, name):
        self.name = name
        self.allocated = {'cpu': 0.0, 'gpu': 0.0, 'mem': 0.0}
        self.dominant_share = 0.0

    def calculate_dominant_share(self):
        """Calculates and updates the user's dominant share."""
        shares = []
        for resource, total_capacity in CLUSTER_CAPACITY.items():
            if total_capacity > 0:
                share = self.allocated[resource] / total_capacity
                shares.append(share)
        
        # The dominant share is the maximum (most constrained) share
        self.dominant_share = max(shares) if shares else 0.0
        return self.dominant_share

    # --- Heap Comparison Methods ---
    # The heapq uses these methods for min-heap behavior.
    # We want the User with the *smallest* dominant share to be the highest priority.
    
    # __lt__ (less than) determines priority in the min-heap
    def __lt__(self, other):
        # Prioritize the user with the lower dominant share
        return self.dominant_share < other.dominant_share
    
    # Optional: __eq__ (equal) for tie-breaking/stability
    def __eq__(self, other):
        return self.dominant_share == other.dominant_share
    
    def __repr__(self):
        return (f"User(name='{self.name}', DRF_Share={self.dominant_share:.4f}, "
                f"Allocated={self.allocated})")

def allocate_task(users_heap, task_resources):
    """
    Simulates allocating a task to the user with the lowest dominant share.
    
    Args:
        users_heap (list): The min-heap of User objects.
        task_resources (dict): The resources required by the task.
        
    Returns:
        User or None: The user who received the task.
    """
    if not users_heap:
        print("No users in the system.")
        return None
    
    # 1. Retrieve the user with the minimum dominant share (O(1))
    # We use heapreplace to pop the min and then push it back later (O(log N))
    # Note: We must pop, update, and then push back to maintain the heap property.
    user_to_allocate = heapq.heappop(users_heap)
    
    # 2. Check Feasibility (simplified: assumes task fits remaining cluster capacity)
    # A real scheduler would check if the cluster has enough resources left.
    
    # 3. Allocation: Update the user's resource usage
    for resource, amount in task_resources.items():
        user_to_allocate.allocated[resource] += amount
        
    # 4. Update the user's dominant share
    user_to_allocate.calculate_dominant_share()
    
    # 5. Push the updated user back into the heap (O(log N))
    heapq.heappush(users_heap, user_to_allocate)
    
    return user_to_allocate


# --- Simulation Example ---
print(f"Total Cluster Capacity: {CLUSTER_CAPACITY}")

# Initialize Users
user_a = User('Alice')
user_b = User('Bob')

# Initialize the Min-Heap
# The initial dominant share for all users is 0.0
users_heap = [user_a, user_b]
heapq.heapify(users_heap) # Build the heap (O(N))

# --- Task 1: Alice's CPU-heavy task ---
task_1 = {'cpu': 10.0, 'gpu': 0.0, 'mem': 50.0}
print("\n--- Task 1 Allocation ---")
# Both Alice and Bob have a DRF share of 0.0. Allocation is arbitrary (e.g., Alice first).
allocated_user = allocate_task(users_heap, task_1)
print(f"Task 1 (CPU-heavy) allocated to: {allocated_user.name}")
print(f"Heap Status (Lowest DRF at top): {users_heap}")
# Alice's dominant share is now 10/100 (CPU) = 10.0%

# --- Task 2: Bob's GPU-heavy task ---
task_2 = {'cpu': 5.0, 'gpu': 3.0, 'mem': 10.0}
print("\n--- Task 2 Allocation ---")
# Bob's DRF is 0.0, Alice's is 0.1. Bob gets the task.
allocated_user = allocate_task(users_heap, task_2)
print(f"Task 2 (GPU-heavy) allocated to: {allocated_user.name}")
print(f"Heap Status (Lowest DRF at top): {users_heap}")
# Bob's dominant share is now 3/10 (GPU) = 30.0%

# --- Task 3: Another task (who gets it?) ---
task_3 = {'cpu': 10.0, 'gpu': 0.0, 'mem': 50.0}
print("\n--- Task 3 Allocation ---")
# Alice's DRF: 10/100 (CPU) = 10.0%
# Bob's DRF: 3/10 (GPU) = 30.0%
# Alice has the lower dominant share (10.0%) and is prioritized.
allocated_user = allocate_task(users_heap, task_3)
print(f"Task 3 allocated to: {allocated_user.name}")
print(f"Heap Status (Lowest DRF at top): {users_heap}")
# Alice's new dominant share: 20/100 (CPU) = 20.0%

# Final Check:
# Alice DRF: max(20/100, 0/10, 100/1024) -> 20.0%
# Bob DRF: max(5/100, 3/10, 10/1024) -> 30.0%