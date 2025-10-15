## Checkpoint-Restart: Fault recovery for long-running jobs. Python: Yes, state serialization.

##That's a vital algorithm for fault recovery in long-running computational or data jobs! Checkpoint-Restart ensures that long processes can survive system failures, saving significant time by resuming from the last valid state rather than starting over.

##I will create a new Python program, checkpoint_restart.py, that simulates a long-running job, implements periodic state checkpointing, simulates a crash, and then recovers and completes the job successfully.

import json
import os
import time
import random

# --- Configuration ---
STATE_FILE = "job_state.json"
CHECKPOINT_INTERVAL = 5     # Save state every 5 iterations
TOTAL_ITERATIONS = 50       # Total work units the job needs to complete
CRASH_POINT = 25            # Iteration number where we force a simulated crash

def save_state(state):
    """Serializes and saves the current job state to a file (checkpoint)."""
    try:
        with open(STATE_FILE, 'w') as f:
            json.dump(state, f, indent=4)
        print(f"\n[CHECKPOINT] State saved successfully at iteration {state['current_iteration']}.")
    except Exception as e:
        print(f"[ERROR] Failed to save state: {e}")

def load_state():
    """Attempts to load the last checkpointed state for recovery."""
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, 'r') as f:
                state = json.load(f)
            print(f"--- RECOVERY SUCCESSFUL ---")
            print(f"Resuming job from iteration {state['current_iteration']} (Total Sum: {state['total_sum']})")
            return state
        except Exception as e:
            print(f"[ERROR] Failed to load checkpoint: {e}. Starting from scratch.")
            # If load fails, delete the corrupted file and start fresh
            os.remove(STATE_FILE) 
    
    # Return initial state if no checkpoint file exists
    return {
        'current_iteration': 0,
        'total_sum': 0,
        'is_first_run': True # Used to inject the crash only on the initial attempt
    }

def run_job(state):
    """The main long-running process loop."""
    start_iteration = state['current_iteration']
    total_sum = state['total_sum']
    
    print(f"\n[JOB START] Starting from iteration {start_iteration}...")

    for i in range(start_iteration + 1, TOTAL_ITERATIONS + 1):
        
        # 1. Simulate Work
        time.sleep(0.01) 
        total_sum += i
        state['current_iteration'] = i
        state['total_sum'] = total_sum
        
        # 2. Crash Simulation (Fault Injection)
        if state['is_first_run'] and i == CRASH_POINT:
            print(f"\n[CRITICAL FAILURE] Simulated system crash at iteration {i}!")
            # Save final state before crash (simulating a good checkpoint or implicit save)
            # In a real system, this crash might happen between checkpoint saves.
            save_state(state) 
            return False # Job failed/crashed
            
        # 3. Checkpointing
        if i % CHECKPOINT_INTERVAL == 0:
            save_state(state)
            
        print(f"  Processing iteration {i}/{TOTAL_ITERATIONS}. Current Sum: {total_sum}", end='\r', flush=True)

    # 4. Job Completion
    state['is_first_run'] = False
    return True # Job succeeded

def main():
    """Orchestrates the job execution and fault recovery process."""
    
    # --- Run 1: Initial attempt with Crash ---
    print("--- FIRST ATTEMPT (Simulating Failure) ---")
    initial_state = load_state()
    job_completed = run_job(initial_state)

    if not job_completed:
        print("\n\nJob failed. Waiting for automated recovery/restart...")
        time.sleep(2) # Simulate system restart delay
        
        # --- Run 2: Recovery attempt ---
        print("\n--- SECOND ATTEMPT (Recovery and Completion) ---")
        restarted_state = load_state()
        final_completion = run_job(restarted_state)
        
        if final_completion:
            print("\n\n✅ Job successfully recovered and completed!")
            print(f"Final Total Sum: {restarted_state['total_sum']}")
            
            # Final cleanup of the state file upon successful completion
            os.remove(STATE_FILE)
            print(f"Cleaned up state file: {STATE_FILE}")
        else:
            print("\n❌ Job failed again during recovery.")

    else:
        print(f"\n\n✅ Job completed on first attempt.")
        # Final cleanup
        if os.path.exists(STATE_FILE):
            os.remove(STATE_FILE)

if __name__ == "__main__":
    main()
## This program provides a working model of the Checkpoint-Restart process:

##State Management: The job state (current_iteration, total_sum) is saved to job_state.json.

##Fault Simulation: The first run deliberately crashes at iteration 25.

##Recovery: The second run loads the state from the job_state.json file and seamlessly continues the loop from iteration 26, ensuring no redundant work is performed.

##This technique is foundational to building resilient long-running services!