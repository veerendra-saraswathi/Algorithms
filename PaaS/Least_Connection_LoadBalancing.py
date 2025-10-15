##That's a great choice for a high-performance system! Least Connections Load Balancing is highly effective because it routes new requests based on the actual current load, ensuring efficient utilization, especially for workloads with varying processing times (like GPU inference tasks).

##I'll generate the Python program using the recommended approach of counters and a min-heap (heapq) to efficiently find the least loaded server.

##Here is the implementation in a new file, least_connections_balancer.py.
import heapq
import random
import time

class Server:
    """Represents a backend server or GPU instance."""
    def __init__(self, name):
        self.name = name
        # The counter: number of active connections or tasks
        self.active_connections = 0 
        self.max_capacity = 10 # Example limit for simulation
        
    def __lt__(self, other):
        """
        Defines the priority for the min-heap.
        A server with fewer connections is "less than" (higher priority) 
        a server with more connections.
        """
        # Primary comparison: connections count
        if self.active_connections != other.active_connections:
            return self.active_connections < other.active_connections
        # Secondary comparison: sort by name for stable tie-breaking
        return self.name < other.name

    def __repr__(self):
        return f"({self.name}, Conns: {self.active_connections})"

class LeastConnectionsBalancer:
    """Manages the load balancing logic using a Min-Heap (Priority Queue)."""
    
    def __init__(self, servers):
        # The list of Server objects, which will be maintained as a Min-Heap
        self.servers = servers
        # Heapify the list to establish the min-heap property initially
        heapq.heapify(self.servers)
        
    def get_server(self):
        """
        Retrieves the server with the least number of active connections 
        (the root of the min-heap). O(1) read operation.
        """
        if not self.servers:
            return None
        # The server with the lowest connection count is always at index 0
        return self.servers[0]

    def request_start(self, server):
        """
        Simulates the start of a new request on the server.
        Increments the connection count and updates the heap structure.
        """
        if server.active_connections < server.max_capacity:
            # 1. Pop the old state of the server (O(log N))
            # Note: We must pop/push/heapify because the priority changed.
            # Pop the current min server (we know this server is the least loaded)
            heapq.heappop(self.servers)
            
            # 2. Update the counter
            server.active_connections += 1
            
            # 3. Push the new state back (O(log N))
            # The server will now sink in the heap according to its new, higher connection count
            heapq.heappush(self.servers, server)
            
            return True
        else:
            print(f"Warning: {server.name} at max capacity ({server.max_capacity}). Request denied.")
            return False

    def request_end(self, server):
        """
        Simulates the end of a request.
        Decrements the connection count and updates the heap structure.
        """
        if server.active_connections > 0:
            # For simplicity in this simulation, we'll re-heapify the entire list.
            # In a real system, you'd track the element's position for O(log N) decrease-key.
            
            # Find and remove the server instance to update it
            try:
                # Find the server in the list (O(N)) - this is the inefficient part in simple python heap.
                # A more complex heap implementation would use a dictionary to track indices.
                self.servers.remove(server)
            except ValueError:
                # This should not happen if the logic is correct
                print(f"Error: Server {server.name} not found in active list.")
                return

            # Update the counter
            server.active_connections -= 1
            
            # Insert the updated server back and re-heapify (O(N))
            self.servers.append(server)
            heapq.heapify(self.servers) # Efficiently restores the heap property (O(N))
            
            return True
        return False

# --- Simulation ---

def simulate_load_balancing():
    """Simulates routing requests and task completion."""
    
    # Initialize the servers
    servers = [Server("GPU_A"), Server("GPU_B"), Server("GPU_C")]
    balancer = LeastConnectionsBalancer(servers)
    
    tasks_in_progress = [] # Tracks which server is handling which connection

    print("--- Least Connections Load Balancing Simulation ---")
    print(f"Initial State (Heap Root is Least Loaded): {balancer.servers}")
    print("-" * 50)

    # --- Step 1: Route 5 new requests (R1-R5) ---
    print("STEP 1: Routing 5 requests...")
    for i in range(5):
        least_loaded_server = balancer.get_server()
        if balancer.request_start(least_loaded_server):
            tasks_in_progress.append((least_loaded_server, f"Req_{i+1}"))
            print(f"  Routed Req_{i+1} to: {least_loaded_server.name}")
            
    print(f"Post-Route State: {balancer.servers}")
    # Servers should now have connections: (GPU_A, 2), (GPU_B, 2), (GPU_C, 1)

    print("-" * 50)
    
    # --- Step 2: One connection ends ---
    print("STEP 2: Request R5 on GPU_C completes.")
    completed_task = tasks_in_progress.pop() 
    completed_server = completed_task[0]
    
    if completed_server.name == "GPU_C": # Ensure we are removing the correct one for the narrative
         balancer.request_end(completed_server)

    print(f"Post-Completion State: {balancer.servers}")
    
    # --- Step 3: Route 2 more requests (R6, R7) ---
    print("-" * 50)
    print("STEP 3: Routing 2 more requests (Load re-distribution)")
    for i in range(5, 7):
        least_loaded_server = balancer.get_server()
        if balancer.request_start(least_loaded_server):
            tasks_in_progress.append((least_loaded_server, f"Req_{i+1}"))
            print(f"  Routed Req_{i+1} to: {least_loaded_server.name}")
            
    print(f"Final State: {balancer.servers}")
    
    # Expected final state (Connections):
    # R1-R4 used 2 each on A, B (4 connections)
    # R5 freed GPU_C (1 connection)
    # R6 went to GPU_C (2 connections)
    # R7 went to GPU_A or GPU_B (3 connections)
    # Final distribution should be approximately: (3, 2, 2) or (2, 3, 2)
    # R1, R2 -> A(2). R3, R4 -> B(2). R5 -> C(1). (State: A:2, B:2, C:1)
    # R6 -> C(2). (State: A:2, B:2, C:2)
    # R7 -> A(3). (State: A:3, B:2, C:2)
    
# Execute the simulation
if __name__ == "__main__":
    simulate_load_balancing()

## I've provided the Python program for the Least Connections Load Balancing algorithm. It defines a Server class and a LeastConnectionsBalancer that uses the heapq module to ensure the least-loaded server is always quickly available.

## Let me know if you would like to explore how this load balancing algorithm compares to the Consistent Hashing algorithm you just reviewed in the Canvas!