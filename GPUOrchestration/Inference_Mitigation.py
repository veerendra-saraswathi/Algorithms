## QoS-based Interference Mitigation: Isolates workloads; uses cgroups sims. Python: Yes, subprocess calls.
##I see you're moving into advanced resource management! You want to integrate QoS-based Interference Mitigation into the scheduling model, simulating how resource isolation (like cgroups) helps maintain performance predictability.

##I will update the rl_scheduler_simulator.py Canvas. I'll introduce a mechanism to detect when multiple jobs with different performance profiles (different tags) land on the same simulated physical node. If that happens, the system will apply a latency penalty to all jobs on that node, simulating performance degradation due to lack of cgroup isolation.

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
# Interference penalty time added when a node runs mixed workloads without isolation
INTERFERENCE_PENALTY_TIME = 0.5 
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

    def _get_interference_status(self):
        """
        QoS Check: Determines which physical nodes are experiencing interference.
        Interference is defined as a node running jobs with more than one unique tag.
        Returns: set of node IDs currently interfered.
        """
        node_tags = {}
        for slot in self.active_slots:
            node_id = slot['node_id']
            tag = slot['job'].tag
            # Use a set to track unique tags per node
            node_tags.setdefault(node_id, set()).add(tag)
            
        interfered_nodes = {
            node_id for node_id, tags in node_tags.items() if len(tags) > 1
        }
        return interfered_nodes

    def _schedule_jobs(self):
        """
        Moves jobs from the queue to active slots, applying simple Load Balancing 
        for node selection. The Anti-Affinity goal is checked implicitly by the 
        interference penalty in _process_active_jobs.
        """
        
        # Determine how many slots are currently free based on RL allocation
        free_active_slots = self.allocated_slots - len(self.active_slots)
        
        if free_active_slots <= 0 or not self.job_queue:
            return

        # Get current job count per node to find the least loaded one
        node_load = {i: 0 for i in range(1, NUM_PHYSICAL_NODES + 1)}
        for slot in self.active_slots:
            node_load[slot['node_id']] += 1
            
        # Get nodes sorted by load (asc)
        sorted_nodes = sorted(node_load.items(), key=lambda item: item[1])

        for _ in range(free_active_slots):
            if not self.job_queue:
                break
                
            job = self.job_queue.popleft()
            
            # --- Load-Balanced Placement Logic ---
            # Pick the ID of the least loaded node
            assigned_node_id = sorted_nodes[0][0]

            # Add job to active slots with placement metadata
            self.active_slots.append({
                'job': job,
                'node_id': assigned_node_id,
                'tag': job.tag
            })
            
            # Update the load count for the chosen node and re-sort for the next iteration
            node_load[assigned_node_id] += 1
            sorted_nodes = sorted(node_load.items(), key=lambda item: item[1])
            
            with print_lock:
                print(f"[SCHEDULER] -> Job-{job.job_id} moved to active slot on Node-{assigned_node_id} (Tag: {job.tag}).")

    def _process_active_jobs(self):
        """
        Processes all active jobs in parallel for one time unit, simulating 
        QoS interference based on node workload mixing (cgroup effect).
        """
        
        # --- 1. QoS Interference Simulation (cgroups effect) ---
        interfered_nodes = self._get_interference_status()
        
        # Work done per job is constant for this cycle
        work_done = 1.0 
        
        # Determine the total time to wait: this is the time of the SLOWEST job (Max time)
        max_time_cost = PROCESSING_UNIT_TIME 
        
        for slot in self.active_slots:
            node_id = slot['node_id']
            job = slot['job']
            
            # Check for interference
            if node_id in interfered_nodes:
                # Interference detected: processing takes longer (Simulates failed cgroups isolation)
                time_cost = PROCESSING_UNIT_TIME + INTERFERENCE_PENALTY_TIME
                # Log only once per job when interference occurs
                if job.remaining_work == job.required_work: 
                     with print_lock:
                        print(f"[{job.job_id}] ⚠️ Interference detected on Node-{node_id}. Latency penalty applied.")
            else:
                # Isolated: Job maintains expected performance 
                time_cost = PROCESSING_UNIT_TIME
            
            # Update the maximum time the thread needs to sleep for this processing cycle
            max_time_cost = max(max_time_cost, time_cost)
            
            # Apply work reduction (regardless of simulated time penalty)
            job.remaining_work -= work_done

        # Simulate the longest execution time required across all active slots
        time.sleep(max_time_cost) 
        
        jobs_to_remove = []
        for slot in self.active_slots:
            if slot['job'].remaining_work <= 0.01:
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
    print(f"QoS/Placement Policy: Interference detected when tags mix across {NUM_PHYSICAL_NODES} nodes.")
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

## 've updated the Canvas, rl_scheduler_simulator.py, to include the following:

## Interference Detection (_get_interference_status): This new method identifies any simulated physical node that is currently running jobs with different JOB_TAGS (e.g., 'DL-A' and 'HPC-B' simultaneously). This mixing simulates a lack of proper QoS isolation.

## QoS Simulation (_process_active_jobs):

## It checks the interference status before processing.

## If a job is on an interfered node, it applies a INTERFERENCE_PENALTY_TIME to the processing delay, simulating the extra latency caused by contention (the cgroups effect).

##The overall thread sleep time is determined by the slowest job (the one with the interference penalty applied), modeling how resource contention delays the entire parallel batch.

## The placement logic in _schedule_jobs now uses simple load balancing, and the consequences of that placement (interference) are handled by the QoS penalty in the processing stage.##
