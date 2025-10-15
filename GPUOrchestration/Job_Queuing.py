## GPU Orchestration
## Job Queuing (e.g., FCFS, SJF, Priority Queuing with Backfilling): Orders GPU tasks; reduces wait times. Python: Yes, heapq for priorities.
## 

import threading
import time
import random
from collections import deque
import sys
import heapq # Added for Priority Queuing

# --- Configuration ---
# Time slice (in seconds) given to a job before potential preemption
TIME_SLICE = 0.5    
# Relative processing power of partition types (Simulates MIG partition sizes)
# A: High Power, B: Low Power
PARTITION_POWER = {'A': 2.0, 'B': 1.0} 

# Synchronization lock for print statements and shared resource access
print_lock = threading.Lock()
job_counter = 0

class GPUJob:
    """Represents a job requiring GPU time."""
    def __init__(self, required_work, job_type):
        global job_counter
        job_counter += 1
        self.job_id = job_counter
        self.required_work = required_work # Total abstract work units
        self.remaining_work = required_work
        self.job_type = job_type # e.g., 'A' (High Power) or 'B' (Low Power)
        self.arrival_time = time.time()
        
    def __repr__(self):
        return f"Job-{self.job_id} (Type:{self.job_type}, Rem:{self.remaining_work:.2f})"

class Partition(threading.Thread):
    """
    Represents a dedicated GPU slice (MIG partition) running concurrently.
    It manages its local job queue using a Min-Heap for Priority Queuing (SRTF).
    """
    def __init__(self, partition_id, partition_type, power):
        super().__init__()
        self.id = partition_id
        self.type = partition_type
        self.power = power
        self.job_queue = [] # Changed from deque to a list for heap implementation
        self.stop_event = threading.Event()

    def run(self):
        """The main loop for processing jobs with priority preemption."""
        with print_lock:
            print(f"[P-{self.id}] Partition operational (Type {self.type}, Power: {self.power}x) [Priority Queuing/SRTF].")
            
        while not self.stop_event.is_set():
            if self.job_queue:
                # Pop the job with the highest priority (lowest remaining work)
                # Heap element is (remaining_work, job_id, job_object)
                _, _, current_job = heapq.heappop(self.job_queue)
                self._process_job(current_job)
            else:
                # Wait briefly if the queue is empty
                time.sleep(0.1) 

    def _process_job(self, job):
        """Simulates processing a job slice and handling preemption."""
        
        # Calculate how much work can be done in one time slice
        # Work Done = Power * Time Slice
        work_done_this_slice = self.power * TIME_SLICE
        
        # Ensure we don't over-process the remaining work
        work_to_perform = min(job.remaining_work, work_done_this_slice)
        
        # Simulate the execution time
        time.sleep(TIME_SLICE)
        
        job.remaining_work -= work_to_perform
        
        with print_lock:
            if job.remaining_work <= 0.01: # Use small tolerance for float comparison
                # Job Finished
                turnaround_time = time.time() - job.arrival_time
                print(f"[{self.id}] ✅ Job-{job.job_id} FINISHED. T-Time: {turnaround_time:.2f}s")
            else:
                # Job Preempted (More work remains)
                job.remaining_work = max(0, job.remaining_work) # Safety check
                
                # Re-queue with new priority (SRTF: the new remaining_work is the priority)
                priority_tuple = (job.remaining_work, job.job_id, job)
                heapq.heappush(self.job_queue, priority_tuple) 
                
                print(f"[{self.id}] ⏸️ Job-{job.job_id} Preempted. Rem Work: {job.remaining_work:.2f}. Re-queued by priority.")

    def add_job(self, job):
        """Adds a job to this partition's local priority queue (SJF/SRTF)."""
        with print_lock:
            print(f"[P-{self.id}] Job-{job.job_id} assigned (Q:{len(self.job_queue)})")
        
        # Priority = remaining work (Shortest Remaining Time First - SRTF)
        # We use job.job_id as a secondary tie-breaker
        priority_tuple = (job.remaining_work, job.job_id, job) 
        heapq.heappush(self.job_queue, priority_tuple)

    def stop(self):
        self.stop_event.set()

class GPUOrchestrator:
    """Manages the creation of partitions and job distribution."""
    def __init__(self, partition_config):
        self.partitions = {}
        for i, (type, count) in enumerate(partition_config.items()):
            power = PARTITION_POWER.get(type, 1.0)
            for j in range(count):
                part_id = f"{type}{j+1}"
                self.partitions[part_id] = Partition(part_id, type, power)
                
    def start_partitions(self):
        """Starts all partition threads."""
        for p in self.partitions.values():
            p.start()
            
    def stop_partitions(self):
        """Stops all partition threads."""
        for p in self.partitions.values():
            p.stop()
            p.join()

    def assign_job(self, job):
        """Simple greedy scheduler: finds the partition matching the job type 
           with the shortest queue and assigns the job there."""
        
        min_queue_len = sys.maxsize
        best_partition = None
        
        # Filter partitions by job type/requirement
        eligible_partitions = [p for p in self.partitions.values() if p.type == job.job_type]

        if not eligible_partitions:
            with print_lock:
                print(f"[SCHEDULER] ERROR: No partition available for Job Type {job.job_type}.")
            return

        # Find the partition with the shortest queue
        for p in eligible_partitions:
            if len(p.job_queue) < min_queue_len:
                min_queue_len = len(p.job_queue)
                best_partition = p
                
        if best_partition:
            best_partition.add_job(job)
        
# --- Simulation ---

if __name__ == "__main__":
    
    # Define the MIG partition setup: 2 high-power (Type A), 2 low-power (Type B)
    partition_config = {'A': 2, 'B': 2}
    
    orchestrator = GPUOrchestrator(partition_config)
    orchestrator.start_partitions()
    
    print("\n--- GPU Orchestration Simulation (Preemptive Time-Sharing) ---")
    print(f"Algorithm: Shortest Remaining Time First (SRTF) Priority Queuing")
    print(f"Configuration: {partition_config}. Time Slice: {TIME_SLICE}s")
    print("-" * 60)
    
    # Create a mix of jobs
    jobs = [
        # Type A jobs (needs high power partition)
        GPUJob(required_work=3.0, job_type='A'),
        GPUJob(required_work=1.5, job_type='A'),
        GPUJob(required_work=5.0, job_type='A'),
        
        # Type B jobs (needs low power partition)
        GPUJob(required_work=1.0, job_type='B'),
        GPUJob(required_work=0.8, job_type='B'),
        GPUJob(required_work=2.5, job_type='B'),
        GPUJob(required_work=1.2, job_type='B'),
    ]

    # Assign jobs to the orchestrator (scheduler)
    for job in jobs:
        orchestrator.assign_job(job)
        time.sleep(0.1) # Stagger job arrival slightly

    print("-" * 60)
    print("All jobs submitted. Waiting for completion...")
    
    # Wait long enough for all jobs to complete (or a reasonable time)
    time.sleep(10) 
    
    print("\n--- Simulation Complete ---")
    orchestrator.stop_partitions()
## Yes, the implementation for Priority Queuing (SRTF) within the GPU partitions is complete in the gpu_orchestrator.py file.

## The current scheduler successfully:

## Uses heapq to prioritize jobs based on the Shortest Remaining Time First (SRTF) principle within each GPU partition's queue.

## Handles preemption and re-queuing of jobs with updated remaining work.

