## Vertical Pod Autoscaler (VPA) Recommendation: Adjusts resource requests; optimizes limits. Python: Yes, ML-based.
##I will integrate the Vertical Pod Autoscaler (VPA) Recommendation logic into the rl_scheduler_simulator.py Canvas.

##This feature simulates an ML-based system that observes job performance and recommends resource adjustments for future jobs of the same type. In this simulation, the VPA:

##Observes the actual turnaround time of completed jobs against an expected baseline (SLO).

##Adjusts a VPA factor for that job's tag:

##If the job finishes much faster than expected, the VPA decreases the factor (recommending fewer resources for the next jobs).

##If the job finishes much slower than expected, the VPA increases the factor (recommending more resources/limits to meet SLO).

##New incoming jobs use this VPA factor to dynamically adjust their initial required_work (simulating the VPA adjusting the Pod's resource requests).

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
# Cost tracking for the Cluster Autoscaler (e.g., cost per allocated slot per time unit)
SLOT_COST_PER_TICK = 0.1 
# VPA adjustment speed and limits
VPA_ADJUSTMENT_FACTOR = 0.05
VPA_MIN_FACTOR = 0.5
VPA_MAX_FACTOR = 2.0
# Lock for thread-safe printing
print_lock = threading.Lock()

# Define the set of tags for Affinity/Anti-Affinity logic
JOB_TAGS = ['DL-A', 'HPC-B', 'INFER-C']
# Number of simulated physical GPU nodes (for placement logic)
NUM_PHYSICAL_NODES = 5 

class GPUJob:
    """Represents a job with a required amount of work and a placement tag."""
    # Updated constructor to accept VPA factor and tag
    def __init__(self, tag, vpa_factor=1.0):
        self.job_id = next(self._id_generator)
        self.tag = tag # Tag is now set externally
        
        # Apply VPA factor to base work range (5 to 20)
        base_work = random.randint(5, 20)
        
        # Adjust required work based on VPA factor (simulating resource request adjustment)
        self.required_work = max(1, int(base_work * vpa_factor)) 
        
        self.remaining_work = self.required_work
        self.arrival_time = time.time()
        self.vpa_factor_used = vpa_factor # Store factor for logging
        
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
        self.active_slots = [] 
        self.allocated_slots = initial_slots # Dynamic resource capacity
        self.stop_event = threading.Event()
        self.stats = {'completed_jobs': 0, 'total_wait_time': 0}
        self.total_cost = 0.0 # New metric for Autoscaler performance
        
        # VPA State: Tracks the recommended adjustment factor for each job tag
        # Factor starts at 1.0 (no adjustment)
        self.vpa_recommendations = {tag: 1.0 for tag in JOB_TAGS} 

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

            # 3. Cluster Autoscaler Cost Tracking
            self.total_cost += self.allocated_slots * SLOT_COST_PER_TICK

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
        Moves jobs from the queue to active slots, applying Node Affinity/Anti-Affinity
        (Predicates/Priorities) before falling back to Load Balancing.
        """
        
        # Determine how many slots are currently free based on RL allocation
        free_active_slots = self.allocated_slots - len(self.active_slots)
        
        if free_active_slots <= 0 or not self.job_queue:
            return

        # 1. Pre-calculate node load and tags for placement decisions
        node_load = {i: 0 for i in range(1, NUM_PHYSICAL_NODES + 1)}
        node_tags = {i: set() for i in range(1, NUM_PHYSICAL_NODES + 1)}
        
        for slot in self.active_slots:
            node_id = slot['node_id']
            node_load[node_id] += 1
            node_tags[node_id].add(slot['job'].tag)
            
        sorted_nodes = sorted(node_load.items(), key=lambda item: item[1])

        # 2. Process free slots
        for _ in range(free_active_slots):
            if not self.job_queue:
                break
                
            job = self.job_queue.popleft()
            
            # --- Kubernetes Predicates & Priorities Logic ---
            
            # Predicates/Filtering: Find interference-free nodes (Pure nodes)
            best_node_id = None
            candidate_pure_nodes = []
            
            for node_id in node_tags:
                current_tags = node_tags[node_id]
                
                # Predicate 1: Is the node completely empty? (Highest score)
                if len(current_tags) == 0:
                    candidate_pure_nodes.append(node_id)
                # Predicate 2: Does the node run only jobs with the incoming job's tag?
                elif len(current_tags) == 1 and job.tag in current_tags:
                    candidate_pure_nodes.append(node_id)

            if candidate_pure_nodes:
                # Priorities (Scoring): Among pure nodes, pick the least loaded one
                pure_sorted_nodes = [node_info for node_info in sorted_nodes if node_info[0] in candidate_pure_nodes]
                
                if pure_sorted_nodes:
                    assigned_node_id = pure_sorted_nodes[0][0]
                    placement_reason = "Affinity/QoS"
                else:
                    # Fallback (Should not happen if logic is correct, but for safety)
                    assigned_node_id = sorted_nodes[0][0]
                    placement_reason = "Load Balance Fallback"
            else:
                # Fallback: All nodes are mixed or full. Use simple Load Balancing.
                assigned_node_id = sorted_nodes[0][0]
                placement_reason = "Load Balance/Mixed"

            # Add job to active slots with placement metadata
            self.active_slots.append({
                'job': job,
                'node_id': assigned_node_id,
                'tag': job.tag
            })
            
            # Update the load count and tag set for the chosen node and re-sort
            node_load[assigned_node_id] += 1
            node_tags[assigned_node_id].add(job.tag)
            sorted_nodes = sorted(node_load.items(), key=lambda item: item[1])
            
            with print_lock:
                print(f"[SCHEDULER] -> Job-{job.job_id} moved to Node-{assigned_node_id} (Tag: {job.tag}) [{placement_reason}].")

    def _process_active_jobs(self):
        """
        Processes all active jobs in parallel for one time unit, simulating 
        QoS interference based on node workload mixing (cgroup effect) 
        and updates VPA recommendations upon job completion.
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
                # Interference detected: processing takes longer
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
            
            # --- VPA Feedback Logic ---
            # 1. Calculate Expected SLO (Target processing time based on work)
            # Baseline: required_work * (Base Processing Time + a small overhead)
            EXPECTED_PROCESSING_TIME = job.required_work * (PROCESSING_UNIT_TIME + 0.1) 
            
            # 2. Determine efficiency ratio (Lower is better, finished faster than expected)
            efficiency_ratio = turnaround_time / EXPECTED_PROCESSING_TIME
            
            current_factor = self.vpa_recommendations[job.tag]
            
            # VPA Recommendation: Adjust the factor for this job's tag
            if efficiency_ratio < 0.8: # Finished much faster (Over-provisioned) -> Recommend less resource
                new_factor = max(VPA_MIN_FACTOR, current_factor - VPA_ADJUSTMENT_FACTOR)
                vpa_action = "DECREASE"
            elif efficiency_ratio > 1.2: # Finished much slower (Under-provisioned/Contention) -> Recommend more resource
                new_factor = min(VPA_MAX_FACTOR, current_factor + VPA_ADJUSTMENT_FACTOR)
                vpa_action = "INCREASE"
            else:
                new_factor = current_factor
                vpa_action = "MAINTAIN"

            self.vpa_recommendations[job.tag] = new_factor
            
            with print_lock:
                print(f"[FINISH] ✅ Job-{job.job_id} completed on Node-{slot['node_id']} (T-Time: {turnaround_time:.2f}s, SLO Ratio: {efficiency_ratio:.2f}).")
                if vpa_action != "MAINTAIN":
                     print(f"[VPA] Tag {job.tag} performance was {vpa_action}D. Factor updated: {current_factor:.2f} -> {new_factor:.2f}")
        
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

class ClusterAutoscalerAgent(threading.Thread):
    """
    Simulates the simple policy of a Cluster Autoscaler, adjusting allocated slots
    based on unschedulable demand (queue length) and underutilization.
    """
    def __init__(self, env):
        super().__init__()
        self.env = env
        self.stop_event = threading.Event()
        self.tick_interval = 1.0 # Check and adjust resources every second

    def run(self):
        """Main loop for the Autoscaler policy execution."""
        
        while not self.stop_event.is_set():
            time.sleep(self.tick_interval)
            
            state = self.env.get_state()
            queue_len = state['queue_length']
            current_slots = state['allocated_slots']
            
            # --- CLUSTER AUTOSCALER POLICY (Least-Waste Expander) ---
            
            new_slots = current_slots

            if queue_len >= 5 and current_slots < MAX_GPU_SLOTS:
                # High Load (Many Unschedulable Pods): Scale up aggressively
                new_slots = min(MAX_GPU_SLOTS, current_slots + 2) 
            elif queue_len >= 1 and current_slots < MAX_GPU_SLOTS:
                # Moderate Load (Some Unschedulable Pods): Scale up slowly
                new_slots = min(MAX_GPU_SLOTS, current_slots + 1) 
            elif queue_len == 0 and current_slots > INITIAL_SLOTS:
                # Idle/Low Load (Underutilization): Scale down to consolidate cost (Least-Waste)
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
            # VPA Integration: Pick tag and use its current recommendation factor
            job_tag = random.choice(JOB_TAGS) 
            vpa_factor = env.vpa_recommendations[job_tag] 
            
            # Create job using the VPA recommended factor
            job = GPUJob(tag=job_tag, vpa_factor=vpa_factor) 
            env.job_queue.append(job)
            with print_lock:
                print(f"[ARRIVAL] New {job} submitted. Queue len: {len(env.job_queue)} (VPA F:{vpa_factor:.2f})")
        
        time.sleep(random.uniform(0.2, 0.8)) # Variable arrival interval

def main():
    
    print("--- Dynamic Allocation Simulation (Elastic Scheduling) ---")
    print(f"Goal: Optimize job latency by dynamically adapting GPU slots (max {MAX_GPU_SLOTS}).")
    print(f"Placement Policy: K8s Predicates/Priorities (Affinity) across {NUM_PHYSICAL_NODES} nodes.")
    print(f"Autoscaling Policy: Cluster Autoscaler (Least-Waste) with cost tracking ({SLOT_COST_PER_TICK}/tick).")
    print(f"Resource Optimization: Vertical Pod Autoscaler (VPA) adjusts job requests (work) based on performance.")
    print("-" * 60)
    
    # 1. Initialize Environment and Agent
    env = RLElasticSchedulerEnv(INITIAL_SLOTS)
    agent = ClusterAutoscalerAgent(env)
    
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
    # Add a check for env.total_cost > 0 to ensure the loop runs at least once
    while (env.job_queue or env.active_slots or env.total_cost == 0) and wait_cycles < 30:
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
    
    print(f"Total Infrastructure Cost (TCO): ${env.total_cost:.2f}")
    print(f"Final VPA Factors: {env.vpa_recommendations}")
    print("--------------------------")

if __name__ == "__main__":
    main()
## rl_scheduler_simulator.py, to include the VPA simulation logic, which dynamically adjusts resource requirements based on observed performance. This allows the system to optimize resource requests over time, reducing waste and improving SLO attainment.

## What part of the resource orchestration pipeline should we model next? We could focus on:

## Checkpointing/Preemption: Simulating interruption of low-priority jobs to serve high-priority ones.

## Energy/Carbon Optimization: Adding a dimension of renewable energy availability to influence scheduling decisions.
