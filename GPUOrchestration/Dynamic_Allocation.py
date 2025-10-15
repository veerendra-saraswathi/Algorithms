## Dynamic Allocation (e.g., Elastic Scheduling with RL like DeepRM): Adapts resources via learning; optimizes for varying loads. Python: Yes, Gym/Stable Baselines.
## I understand you want to implement the concept of Dynamic Allocation or Elastic Scheduling, which uses a learning approach (like a simplified DeepRM or RL model) to adapt resources based on varying job load.

Since we cannot train a full Gym/Stable Baselines model here, I'll generate a Python program, rl_scheduler_simulator.py, that simulates the outcome of such a Reinforcement Learning policy. The scheduler will dynamically increase or decrease the allocated GPU resources based on the observed job queue length, optimizing for low latency while managing resource cost.

Here is the file:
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

class GPUJob:
    """Represents a job with a required amount of work."""
    def __init__(self):
        self.job_id = next(self._id_generator)
        # Random required work units between 5 and 20
        self.required_work = random.randint(5, 20)
        self.remaining_work = self.required_work
        self.arrival_time = time.time()
        
    def __repr__(self):
        return f"Job-{self.job_id} (Work:{self.required_work}, Rem:{self.remaining_work:.2f})"

    # Static ID generator for jobs
    _id_counter = 0
    @staticmethod
    def _id_generator():
        GPUJob._id_counter += 1
        return GPUJob._id_counter

class RLElasticSchedulerEnv(threading.Thread):
    """
    Simulates the resource environment and processing unit.
    The environment's state (queue size) informs the RL agent's action.
    """
    def __init__(self, initial_slots):
        super().__init__()
        self.job_queue = deque()
        self.active_jobs = [] # Jobs currently being processed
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
            if self.active_jobs:
                self._process_active_jobs()
            else:
                time.sleep(0.1) # Short sleep if idle

    def _schedule_jobs(self):
        """Move jobs from the queue to the active list up to slot capacity."""
        while len(self.active_jobs) < self.allocated_slots and self.job_queue:
            job = self.job_queue.popleft()
            self.active_jobs.append(job)
            with print_lock:
                print(f"[SCHEDULER] -> Job-{job.job_id} moved to active slot.")

    def _process_active_jobs(self):
        """Processes all active jobs in parallel for one time unit."""
        
        # Work done per job = 1 unit
        work_done = 1.0 
        
        # Time required to process 'work_done' units across all active jobs
        # Since we simulate parallel processing, this time is constant.
        time_to_sleep = PROCESSING_UNIT_TIME 
        time.sleep(time_to_sleep)

        jobs_to_remove = []
        for job in self.active_jobs:
            job.remaining_work -= work_done
            
            if job.remaining_work <= 0.01:
                jobs_to_remove.append(job)
                
        # Update statistics and log completed jobs
        for job in jobs_to_remove:
            self.active_jobs.remove(job)
            turnaround_time = time.time() - job.arrival_time
            self.stats['completed_jobs'] += 1
            self.stats['total_wait_time'] += turnaround_time
            with print_lock:
                print(f"[FINISH] ✅ Job-{job.job_id} completed. T-Time: {turnaround_time:.2f}s.")
        
    def get_state(self):
        """The 'observation' for the RL agent: queue length and active slots."""
        return {
            'queue_length': len(self.job_queue),
            'active_slots': len(self.active_jobs),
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
    while (env.job_queue or env.active_jobs) and wait_cycles < 30:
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

## This program, rl_scheduler_simulator.py, simulates Elastic Scheduling:

##Environment (RLElasticSchedulerEnv): Tracks the job queue, processes jobs using a dynamic number of allocated_slots, and provides the state (queue length) to the agent.

##Agent (RLSchedulerAgent): Acts as the learned policy. It monitors the queue length and dynamically scales the allocated_slots up when the queue grows (high load) and scales them down when the queue is empty (low load), optimizing the trade-off between job latency and resource cost.

## This model demonstrates the fundamental mechanism of how an RL-driven scheduler adapts resources based on live demand.