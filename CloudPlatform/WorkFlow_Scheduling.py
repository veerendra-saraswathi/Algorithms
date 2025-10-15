## Workflow Scheduling (DAG-based): Orchestrates tasks across services (e.g., Airflow-like); handles dependencies. Python: Yes, graph libs like networkx.
##That's a vital component of any modern data platform! Workflow Scheduling (DAG-based), which ensures tasks execute in the correct order, is efficiently handled in Python using graph libraries like networkx.

## I'm generating a single Python file that implements a conceptual WorkflowScheduler. This program defines tasks and their dependencies as a Directed Acyclic Graph (DAG), uses networkx to find the correct execution order via topological sorting, and then simulates the workflow execution.

import networkx as nx
import time
from collections import deque

def execute_task(task_name):
    """Simulates the execution of a single task."""
    print(f"  [START] Executing task: {task_name}")
    # Simulate variable task execution time
    process_time = random.uniform(0.1, 0.5) 
    time.sleep(process_time)
    print(f"  [FINISH] Task {task_name} completed in {process_time:.2f}s.")
    return True

class WorkflowScheduler:
    """
    Manages and executes a workflow defined as a Directed Acyclic Graph (DAG).
    Uses networkx for dependency management and topological sorting.
    """
    def __init__(self, workflow_name):
        self.workflow_name = workflow_name
        # Use networkx's DiGraph (Directed Graph) to store tasks and dependencies
        self.dag = nx.DiGraph()
        self.tasks = {}

    def add_task(self, task_name, function):
        """Adds a task (node) to the graph."""
        self.dag.add_node(task_name)
        self.tasks[task_name] = function

    def add_dependencies(self, dependencies):
        """
        Adds dependencies (edges) to the graph.
        Dependencies format: list of (predecessor, successor) tuples.
        """
        self.dag.add_edges_from(dependencies)
        print(f"Workflow '{self.workflow_name}' has {self.dag.number_of_nodes()} tasks and {self.dag.number_of_edges()} dependencies.")

    def schedule(self):
        """
        Generates the sequential execution order using Topological Sort.
        This is the core of DAG-based scheduling.
        """
        try:
            # nx.topological_sort ensures that predecessors always appear before 
            # their successors in the resulting list.
            execution_order = list(nx.topological_sort(self.dag))
            return execution_order
        except nx.NetworkXUnfeasible:
            # This exception is raised if the graph is NOT acyclic (it contains a cycle)
            print("ERROR: Detected a circular dependency (cycle) in the workflow.")
            print("The workflow cannot be scheduled.")
            return None

    def run_workflow(self):
        """
        Simulates running the tasks in the correct scheduled order.
        """
        start_time = time.time()
        order = self.schedule()
        
        if not order:
            return False

        print("\n--- Workflow Execution Plan ---")
        print(f"Execution Order (Topological Sort): {order}")
        print("-" * 35)

        for task_name in order:
            print(f"[STATUS] Starting dependent task: {task_name}")
            try:
                task_function = self.tasks.get(task_name, execute_task)
                # The task function is called here
                task_function(task_name) 
            except Exception as e:
                print(f"!!! FATAL: Task {task_name} failed. Halting workflow. Error: {e}")
                return False

        end_time = time.time()
        print("-" * 35)
        print(f"✅ Workflow '{self.workflow_name}' successfully completed in {end_time - start_time:.2f} seconds.")
        return True


# --- Example Workflow Definition (Airflow-like DAG) ---

if __name__ == "__main__":
    import random
    
    # 1. Initialize the scheduler
    data_pipeline = WorkflowScheduler("Data ETL and ML Pipeline")

    # 2. Define Tasks
    tasks_to_add = [
        "A_Ingest_Raw",
        "B_Clean_Data",
        "C_Transform_Schema",
        "D_Train_Model",
        "E_Validate_Model",
        "F_Generate_Report",
        "G_Archive_Data"
    ]
    for task in tasks_to_add:
        data_pipeline.add_task(task, execute_task)

    # 3. Define Dependencies (The edges of the DAG)
    # Format: (predecessor, successor)
    dependencies = [
        ("A_Ingest_Raw", "B_Clean_Data"),       # Clean must wait for Ingest
        ("B_Clean_Data", "C_Transform_Schema"), # Transform must wait for Clean
        
        ("C_Transform_Schema", "D_Train_Model"),# Model training depends on transformed data
        ("C_Transform_Schema", "G_Archive_Data"),# Archiving can start once data is transformed
        
        ("D_Train_Model", "E_Validate_Model"),  # Validation must wait for training
        
        ("E_Validate_Model", "F_Generate_Report") # Report requires validated model
    ]
    
    data_pipeline.add_dependencies(dependencies)

    # 4. Run the Workflow
    data_pipeline.run_workflow()

    # --- Test Case: Circular Dependency ---
    print("\n\n" + "="*50)
    print("TEST CASE: Circular Dependency Check")
    
    cycle_pipeline = WorkflowScheduler("Cycle Test")
    cycle_pipeline.add_task("X", execute_task)
    cycle_pipeline.add_task("Y", execute_task)
    cycle_pipeline.add_task("Z", execute_task)
    
    # X -> Y, Y -> Z, Z -> X (A cycle!)
    cycle_dependencies = [("X", "Y"), ("Y", "Z"), ("Z", "X")]
    cycle_pipeline.add_dependencies(cycle_dependencies)
    cycle_pipeline.run_workflow()

## This program successfully models the workflow dependencies. When you run the main example, you'll see the scheduler using topological sort to determine the safe execution order (e.g., A runs before B, which runs before C, and so on). I also included a test case to show how the algorithm correctly detects and rejects a workflow that contains a circular dependency (a cycle), which is crucial for preventing deadlocks in real-world systems.

##Let me know if you'd like to integrate this scheduler with other concepts, like Resource Assignment (Knapsack) to decide which task gets the next CPU/GPU!


