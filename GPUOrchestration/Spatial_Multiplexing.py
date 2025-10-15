## Spatial Multiplexing (MPS): Multi-process GPU sharing; efficient for DL training. Python: Yes, NVIDIA wrappers.
##This is an excellent step for high-performance cloud platforms, as Spatial Multiplexing (MPS)—specifically NVIDIA's Multi-Process Service—allows multiple deep learning (DL) training jobs to run concurrently on a single GPU with minimal overhead, dramatically increasing utilization.

##Since we cannot use the proprietary CUDA or NVIDIA wrappers directly in this environment, I've created a Python program, mps_simulator.py, that uses threading to simulate the effect of MPS: a central daemon rapidly context-switching between multiple client jobs to maximize the single GPU's processing rate.

import threading
import time
import random
from collections import deque

# --- Configuration ---
# Represents the processing rate of the single shared GPU (Work Units per second)
GPU_PROCESSING_RATE = 10.0 
# Time slice given to each client job by the MPS server before context switch
TIME_SLICE = 0.2 
# The total number of client processes/threads to simulate
NUM_CLIENTS = 5

# Synchronization locks
print_lock = threading.Lock()
job_counter = 0

class GPUJob:
    """Represents a Deep Learning training job."""
    def __init__(self, required_work):
        global job_counter
        job_counter += 1
        self.job_id = job_counter
        self.required_work = required_work # Total work units (e.g., iterations)
        self.remaining_work = required_work
        self.start_time = time.time()
        
    def __repr__(self):
        return f"Job-{self.job_id} (Rem:{self.remaining_work:.2f})"

class MPSServer(threading.Thread):
    """
    Simulates the NVIDIA Multi-Process Service (MPS) Daemon.
    It multiplexes access to the single GPU among multiple client jobs.
    """
    def __init__(self):
        super().__init__()
        self.job_queue = deque()
        self.stop_event = threading.Event()
        self.lock = threading.Lock()

    def add_job(self, job):
        """Client threads use this method to submit jobs."""
        with self.lock:
            self.job_queue.append(job)
            with print_lock:
                print(f"[MPS SERVER] Job-{job.job_id} submitted. Queue size: {len(self.job_queue)}")

    def run(self):
        """The MPS daemon's main loop: processes jobs in round-robin."""
        with print_lock:
            print(f"[MPS SERVER] Daemon started. GPU Rate: {GPU_PROCESSING_RATE} WU/s.")
            
        while not self.stop_event.is_set():
            if self.job_queue:
                # 1. Select the next job (Round-Robin)
                current_job = None
                with self.lock:
                    if self.job_queue:
                        current_job = self.job_queue.popleft()

                if current_job:
                    self._process_slice(current_job)
                    
            else:
                # Idle wait
                time.sleep(0.01) 

    def _process_slice(self, job):
        """Processes one time slice for the current job."""
        
        # Calculate work done: Rate * Time_Slice
        work_done = GPU_PROCESSING_RATE * TIME_SLICE
        
        # Actual time spent is the time slice duration
        time.sleep(TIME_SLICE)
        
        # Ensure we don't over-process
        work_to_perform = min(job.remaining_work, work_done)
        job.remaining_work -= work_to_perform
        
        with print_lock:
            if job.remaining_work <= 0.01:
                # Job Finished
                turnaround_time = time.time() - job.start_time
                print(f"[MPS SERVER] ✅ Job-{job.job_id} FINISHED. T-Time: {turnaround_time:.2f}s")
            else:
                # Job Preempted/Context Switched
                # Put job back in the queue for the next round
                with self.lock:
                    self.job_queue.append(job)
                # print(f"[MPS SERVER] 🔄 Job-{job.job_id} context switched. Rem: {job.remaining_work:.2f}")

    def stop(self):
        self.stop_event.set()

class MPSClient(threading.Thread):
    """Simulates a client process running a DL training job."""
    def __init__(self, client_id, mps_server, work_units):
        super().__init__()
        self.client_id = client_id
        self.mps_server = mps_server
        self.job = GPUJob(work_units)

    def run(self):
        with print_lock:
            print(f"[CLIENT {self.client_id}] Submitting Job-{self.job.job_id} (Work: {self.job.required_work:.2f})")
            
        # Submit the job to the centralized MPS server
        self.mps_server.add_job(self.job)
        
        # The client thread now implicitly waits, as its job is being processed by the server

# --- Simulation Execution ---

if __name__ == "__main__":
    
    # 1. Initialize the central MPS Server
    mps_server = MPSServer()
    mps_server.start()
    
    time.sleep(0.5) # Give the server time to start

    print("\n--- MPS (Spatial Multiplexing) Simulation ---")
    print(f"Goal: Run {NUM_CLIENTS} DL jobs concurrently on a single GPU.")
    print("-" * 60)
    
    # 2. Create and start client threads, each submitting a job
    clients = []
    
    # Define varied workload sizes to show the time-sharing effect
    workloads = [10.0, 5.0, 15.0, 7.5, 12.0]
    
    for i in range(NUM_CLIENTS):
        client = MPSClient(i + 1, mps_server, workloads[i % len(workloads)])
        clients.append(client)
        client.start()
        time.sleep(random.uniform(0.01, 0.2)) # Stagger submission slightly

    # 3. Wait for the simulation to run and jobs to complete
    # Wait until the MPS server queue is empty and jobs are finished
    
    # Simple wait based on estimated maximum time (Max Work / Rate)
    max_work = max(workloads)
    total_time_estimate = (sum(workloads) / GPU_PROCESSING_RATE) + 2.0 
    
    print("-" * 60)
    print(f"Waiting for jobs to clear (Estimated run time: {total_time_estimate:.1f}s)...")
    time.sleep(total_time_estimate + 1) # Add buffer time
    
    # 4. Stop the server and clean up
    print("\n--- Simulation Cleanup ---")
    mps_server.stop()
    mps_server.join()
    
    # Wait for client threads (though they should be done after submitting)
    for client in clients:
        if client.is_alive():
            client.join()
            
    print("Simulation finished. All jobs were processed concurrently.")

##This program models the core function of MPS:

##Central Server: The MPSServer acts as the single entry point to the GPU, minimizing the number of context switches at the kernel level.

##Concurrency: Multiple MPSClient threads submit their jobs. The server processes these jobs in a round-robin fashion, rapidly switching between them every TIME_SLICE.

##High Utilization: This guarantees that the GPU is never idle as long as there are jobs in the queue, effectively maximizing the utilization of the expensive GPU resource by sharing it among multiple processes.

##Would you like to explore how this efficiency model interacts with Multi-Objective Optimization (Genetic Algorithms), which we covered earlier, to find the ideal number of concurrent MPS jobs for a given cost/latency target?
