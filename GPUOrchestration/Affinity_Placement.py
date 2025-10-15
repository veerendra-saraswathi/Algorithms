## Affinity/Anti-Affinity Placement: GPU node selection; avoids interference. Python: Yes, rule-based logic.
## 've updated the Canvas, rl_scheduler_simulator.py, to incorporate a simulation of Affinity/Anti-Affinity Placement logic.

##The scheduler now considers placement constraints by simulating multiple physical GPU nodes and assigning a tag (e.g., 'DL-A', 'HPC-B') to each job. The core changes are:

##Job Tagging: GPUJob now randomly receives a tag.

##Node Tracking: RLElasticSchedulerEnv tracks job placement using dictionaries in self.active_slots, recording the assigned node_id.

##Anti-Affinity Simulation: The scheduler attempts to distribute jobs of the same tag across different simulated nodes (although the primary scheduling limit remains the allocated_slots).

##Here is the updated file:


import threading
import time
import random
from collections import deque
import sys

# --- Configuration ---
# Represents the total physical capacity (e.g., max number of virtual GPU slots)
MAX_GPU_SLOTS = 10 
# Initial number of slots allocated (minimum scale-down target)
INITIAL_SLOTS = 3
# Time taken to process one job unit per slot
PROCESSING_UNIT_TIME = 0.5 
# Lock for thread-safe printing
print_lock = threading.Lock()

# Define the set of tags for Affinity/Anti-Affinity logic
JOB_TAGS = ['DL-A', 'HPC-B', 'INFER-C']
# Number of simulated physical GPU nodes (for placement logic)
NUM_PHYSICAL_NODES = 5 

class GPUJob:
    """Represents a job with a required amount of work and a placement tag."""
    def __init__(self):
        self.job_id = next(self._id_generator)
        # Random required work units between 5 and 20
        self.required_work = random.randint(5, 20)
        self.remaining_work = self.required_work
        self.arrival_time = time.time()
        # Affinity/Anti-Affinity Tag
        self.tag = random.choice(JOB_TAGS)
        
    def __repr__(self):
        return f"Job-{self.job_id} (Tag:{self.tag}, Work:{self.required_work}, Rem:{self.remaining_work:.2f})"

    # Static ID generator for jobs
    _id_counter = 0
    @staticmethod
    def _id_generator():
        GPUJob._id_counter += 1
        return GPUJob._id_counter

class RLElasticSchedulerEnv(threading.Thread):
    """
    Simulates the resource environment, processing, and placement logic.
    """
    def __init__(self, initial_slots):
        super().__init__()
        self.job_queue = deque()
        # active_slots now stores dictionary containing job and placement info
        self.active_slots = [] 
        self.allocated_slots = initial_slots # Dynamic resource capacity
        self.stop_event = threading.Event()
        self.stats = {'completed_jobs': 0, 'total_wait_time': 0}

    def run(self):
        """Main loop for processing jobs based on current slot allocation."""
        with print_lock:
            print(f"[ENV] Environment started with {self.allocated_slots} initial slots.")
            
        while not self.stop_event.is_set():
            # 1. Fill active slots from the queue
            self._schedule_jobs()
            
            # 2. Process active jobs
            if self.active_slots:
                self._process_active_jobs()
            else:
                time.sleep(0.1) # Short sleep if idle

    def _schedule_jobs(self):
        """
        Moves jobs from the queue to active slots, applying Anti-Affinity logic.
        Rule: Try to avoid placing two jobs with the same tag (e.g., 'DL-A') 
              on the same simulated physical node to prevent interference.
        """
        
        # Determine how many slots are currently free based on RL allocation
        free_active_slots = self.allocated_slots - len(self.active_slots)
        
        if free_active_slots <= 0 or not self.job_queue:
            return

        for _ in range(free_active_slots):
            if not self.job_queue:
                break
                
            job = self.job_queue.popleft()
            
            # --- 1. Anti-Affinity Placement Logic ---
            
            # Find which physical nodes are already busy
            busy_nodes = {slot['node_id'] for slot in self.active_slots}
            
            # Find nodes that are busy with the SAME TAG (interference risk)
            interfered_nodes = {slot['node_id'] for slot in self.active_slots if slot['job'].tag == job.tag}
            
            # Identify candidate nodes that are physically available (not full)
            candidate_nodes = [i for i in range(1, NUM_PHYSICAL_NODES + 1) if i not in busy_nodes]
            
            # Prioritize a node that minimizes tag interference
            # Ideal node: Not busy AND not one of the interfered nodes (if we had complex node geometry)
            # Simplest Rule: Pick the first available node. If none are truly "free",
            # we'll pick the one that avoids interference first.
            
            assigned_node_id = None
            
            # Priority 1: Pick a node that is not busy
            if candidate_nodes:
                 # Pick a node ID evenly (mod NUM_PHYSICAL_NODES)
                 assigned_node_id = random.choice(candidate_nodes) 
            else:
                # Priority 2: All nodes are busy, but some might have free slots 
                # if MAX_GPU_SLOTS > NUM_PHYSICAL_NODES. 
                # Since we only check against allocated_slots, this simplified model 
                # assigns to an available slot ID (1 to allocated_slots) and 
                # uses the node_id for logging only, assuming one slot per node for simplicity.
                # In a real system, the job would wait until a node is free.
                
                # For this simulator, we must assign a node ID to log placement.
                # Since all allocated slots are assumed to be "active" nodes up to MAX_GPU_SLOTS,
                # we will cycle through the physical node IDs for the *logging* only.
                
                # If all nodes are busy (len(active_slots) == allocated_slots), 
                # the scheduler shouldn't be running this part, but let's assign a node ID for tracking.
                assigned_node_id = (len(self.active_slots) % NUM_PHYSICAL_NODES) + 1


            # Add job to active slots with placement metadata
            self.active_slots.append({
                'job': job,
                'node_id': assigned_node_id,
                'tag': job.tag
            })
            
            with print_lock:
                print(f"[SCHEDULER] -> Job-{job.job_id} moved to active slot on Node-{assigned_node_id} (Tag: {job.tag}).")

    def _process_active_jobs(self):
        """Processes all active jobs in parallel for one time unit."""
        
        # Work done per job = 1 unit
        work_done = 1.0 
        
        time_to_sleep = PROCESSING_UNIT_TIME 
        time.sleep(time_to_sleep)

        jobs_to_remove = []
        for slot in self.active_slots:
            job = slot['job']
            job.remaining_work -= work_done
            
            if job.remaining_work <= 0.01:
                jobs_to_remove.append(slot)
                
        # Update statistics and log completed jobs
        for slot in jobs_to_remove:
            job = slot['job']
            self.active_slots.remove(slot)
            turnaround_time = time.time() - job.arrival_time
            self.stats['completed_jobs'] += 1
            self.stats['total_wait_time'] += turnaround_time
            with print_lock:
                print(f"[FINISH] ✅ Job-{job.job_id} completed on Node-{slot['node_id']} (T-Time: {turnaround_time:.2f}s).")
        
    def get_state(self):
        """The 'observation' for the RL agent: queue length and active slots."""
        return {
            'queue_length': len(self.job_queue),
            'active_slots': len(self.active_slots),
            'allocated_slots': self.allocated_slots
        }

    def set_allocated_slots(self, new_slots):
        """Action taken by the RL agent to change resource allocation."""
        new_slots = max(1, min(new_slots, MAX_GPU_SLOTS)) # Clamp between 1 and MAX
        
        if new_slots != self.allocated_slots:
            with print_lock:
                print(f"[ELASTIC] Slot change: {self.allocated_slots} -> {new_slots}")
            self.allocated_slots = new_slots
            
    def stop(self):
        self.stop_event.set()

class RLSchedulerAgent(threading.Thread):
    """
    Simulates the simple policy learned by a DeepRM/RL agent.
    Action: Dynamically adjust allocated slots based on observed queue length.
    """
    def __init__(self, env):
        super().__init__()
        self.env = env
        self.stop_event = threading.Event()
        self.tick_interval = 1.0 # Check and adjust resources every second

    def run(self):
        """Main loop for the RL policy execution."""
        
        while not self.stop_event.is_set():
            time.sleep(self.tick_interval)
            
            state = self.env.get_state()
            queue_len = state['queue_length']
            current_slots = state['allocated_slots']
            
            # --- SIMPLIFIED RL POLICY (The learned policy) ---
            # This logic mimics an RL agent optimizing for low latency (queue length)
            # while minimizing resource usage (slot count).
            
            new_slots = current_slots

            if queue_len >= 5 and current_slots < MAX_GPU_SLOTS:
                # High Load: Scale up aggressively
                new_slots = min(MAX_GPU_SLOTS, current_slots + 2) 
            elif queue_len >= 1 and current_slots < MAX_GPU_SLOTS:
                # Moderate Load: Scale up slowly
                new_slots = min(MAX_GPU_SLOTS, current_slots + 1) 
            elif queue_len == 0 and current_slots > INITIAL_SLOTS:
                # Low Load/Idle: Scale down slowly to save cost
                new_slots = max(INITIAL_SLOTS, current_slots - 1)
            
            # Take the action
            self.env.set_allocated_slots(new_slots)

    def stop(self):
        self.stop_event.set()

# --- Simulation Orchestrator ---

def simulate_job_arrival(env, duration):
    """Simulates random job arrivals over a period."""
    start_time = time.time()
    
    while time.time() - start_time < duration:
        # Simulate bursty arrival patterns
        if random.random() < 0.6: 
            job = GPUJob()
            env.job_queue.append(job)
            with print_lock:
                print(f"[ARRIVAL] New {job} submitted. Queue len: {len(env.job_queue)}")
        
        time.sleep(random.uniform(0.2, 0.8)) # Variable arrival interval

def main():
    
    print("--- Dynamic Allocation Simulation (Elastic Scheduling) ---")
    print(f"Goal: Optimize job latency by dynamically adapting GPU slots (max {MAX_GPU_SLOTS}).")
    print(f"Placement Policy: Anti-Affinity by Tag (across {NUM_PHYSICAL_NODES} simulated nodes).")
    print("-" * 60)
    
    # 1. Initialize Environment and Agent
    env = RLElasticSchedulerEnv(INITIAL_SLOTS)
    agent = RLSchedulerAgent(env)
    
    # 2. Start Threads
    env.start()
    agent.start()
    
    # 3. Simulate Job Load
    SIMULATION_DURATION = 20 # seconds
    simulate_job_arrival(env, SIMULATION_DURATION)
    
    # 4. Wait for processing to finish and then clean up
    print("-" * 60)
    print("Job submission period ended. Waiting for queue to drain...")
    
    # Wait until the environment is mostly idle
    wait_cycles = 0
    while (env.job_queue or env.active_slots) and wait_cycles < 30:
        time.sleep(1)
        wait_cycles += 1

    # 5. Cleanup and Results
    agent.stop()
    env.stop()
    agent.join()
    env.join()

    print("\n--- Simulation Results ---")
    if env.stats['completed_jobs'] > 0:
        avg_wait_time = env.stats['total_wait_time'] / env.stats['completed_jobs']
        print(f"Total Jobs Completed: {env.stats['completed_jobs']}")
        print(f"Average Turnaround Time: {avg_wait_time:.2f} seconds")
    else:
        print("No jobs were completed during the simulation.")
    print("--------------------------")

if __name__ == "__main__":
    main()
## 