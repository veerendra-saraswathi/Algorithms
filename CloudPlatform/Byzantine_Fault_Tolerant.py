## Byzantine Fault Tolerance (BFT): Ensures resilience in distributed cloud; handles failures. Python: Yes, consensus sims.
##  acknowledge your request to generate a Python program for the Byzantine Fault Tolerance (BFT) algorithm, referencing the context of the Canvas for guidance. I will create a new file, byzantine_fault_tolerance.py, which simulates a simplified Practical Byzantine Fault Tolerance (PBFT) consensus mechanism.

## This simulation demonstrates how replicas (nodes) achieve consensus on an operation, even when one node is faulty (Byzantine).

import threading
import time
import random
import hashlib
from collections import defaultdict

# --- Configuration for Byzantine Fault Tolerance (PBFT simplified) ---

# N = Total number of replicas (nodes)
N = 4
# F = Maximum number of faulty (Byzantine) replicas allowed (N >= 3F + 1)
# With N=4, we can tolerate F=1 faulty node.
F = 1 
# Consensus threshold: 2F + 1 messages needed to agree
CONSENSUS_THRESHOLD = 2 * F + 1 

class Node(threading.Thread):
    """Represents a replica (Primary or Backup) in the BFT cluster."""
    def __init__(self, node_id, is_faulty=False):
        super().__init__()
        self.id = node_id
        self.is_faulty = is_faulty
        self.state = {}           # Stores operation state (v: view, n: sequence number, d: digest)
        self.message_log = defaultdict(list) # Log of received PREPARE/COMMIT messages
        self.is_primary = (node_id == 0) # Node 0 is the designated primary
        self.cluster = []         # Reference to all nodes in the cluster
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        
        print(f"[Node {self.id}] Initialized {'(FAULTY)' if self.is_faulty else ''}")

    def set_cluster(self, cluster):
        """Sets the reference to the entire cluster."""
        self.cluster = cluster

    def _broadcast(self, msg_type, content):
        """Simulates sending a message to all other nodes (including self)."""
        for node in self.cluster:
            if node.id != self.id:
                # Use a small delay to simulate network latency
                time.sleep(random.uniform(0.001, 0.01)) 
                node.receive_message(self.id, msg_type, content)

    def receive_message(self, sender_id, msg_type, content):
        """Handles incoming messages and triggers state transitions."""
        
        # Faulty node behavior: drop, delay, or send incorrect messages
        if self.is_faulty and random.random() < 0.2:
            # 20% chance of dropping a message if faulty
            # print(f"[FAULT] Node {self.id} dropped message from {sender_id}")
            return

        with self.lock:
            # ----------------------------------------
            # PHASE 1: PRE-PREPARE (Only the Primary sends this)
            # ----------------------------------------
            if msg_type == "PRE-PREPARE":
                self._handle_pre_prepare(sender_id, content)

            # ----------------------------------------
            # PHASE 2: PREPARE
            # ----------------------------------------
            elif msg_type == "PREPARE":
                self._handle_prepare(sender_id, content)

            # ----------------------------------------
            # PHASE 3: COMMIT
            # ----------------------------------------
            elif msg_type == "COMMIT":
                self._handle_commit(sender_id, content)

    def _get_digest(self, operation):
        """Generates a cryptographic digest (hash) of the operation."""
        return hashlib.sha256(operation.encode()).hexdigest()

    # --- PRIMARY NODE STARTUP ---
    def start_request(self, operation, view=1, seq_num=1):
        """Called by the client (simulation) to start a consensus round."""
        if not self.is_primary:
            print(f"[ERROR] Node {self.id} is not the primary.")
            return

        digest = self._get_digest(operation)
        self.state = {'v': view, 'n': seq_num, 'd': digest, 'op': operation}
        
        print(f"\n[PRIMARY {self.id}] Starting consensus for '{operation}' (Digest: {digest[:6]}...)")
        
        # Broadcast the PRE-PREPARE message to all backups
        content = {'v': view, 'n': seq_num, 'd': digest, 'op': operation}
        self._broadcast("PRE-PREPARE", content)

    # --- BACKUP NODE PHASE HANDLERS ---

    def _handle_pre_prepare(self, primary_id, content):
        """Backups receive PRE-PREPARE and move to the PREPARE phase."""
        if self.is_primary: return

        v, n, d, op = content['v'], content['n'], content['d'], content['op']
        
        # 1. Verification: Check if digest matches the operation
        if d != self._get_digest(op):
            if not self.is_faulty:
                print(f"[Node {self.id}] Verification FAILED: Digest mismatch. Ignoring.")
                return

        # 2. Accept and store the state
        self.state = {'v': v, 'n': n, 'd': d, 'op': op}
        print(f"[Node {self.id}] Accepted PRE-PREPARE (n={n}). Broadcasting PREPARE.")
        
        # 3. Move to PREPARE phase
        prepare_content = {'v': v, 'n': n, 'd': d}
        self._broadcast("PREPARE", prepare_content)

    def _handle_prepare(self, sender_id, content):
        """Collects PREPARE messages and checks for the 2F+1 threshold."""
        v, n, d = content['v'], content['n'], content['d']
        
        # The key for logging messages is the operation ID: (view, seq_num, digest)
        msg_key = (v, n, d)
        
        # Only log messages matching the local state (if set)
        if self.state and self.state['v'] == v and self.state['n'] == n and self.state['d'] == d:
            
            # Check for duplicate sender
            if sender_id not in [m['sender'] for m in self.message_log[msg_key] if m['type'] == 'PREPARE']:
                self.message_log[msg_key].append({'type': 'PREPARE', 'sender': sender_id})
                
                # Count current PREPARE messages (including implicit self-prepared)
                prepare_count = len([m for m in self.message_log[msg_key] if m['type'] == 'PREPARE']) + 1 # +1 for self
                
                # 1. Check for PREPARE consensus threshold
                if prepare_count >= CONSENSUS_THRESHOLD:
                    # Check if COMMIT phase has already started for this operation
                    if not any(m['type'] == 'COMMIT' for m in self.message_log[msg_key]):
                        print(f"[Node {self.id}] Reached PREPARE consensus ({prepare_count}/{CONSENSUS_THRESHOLD}). Broadcasting COMMIT.")
                        
                        # 2. Move to COMMIT phase
                        commit_content = {'v': v, 'n': n, 'd': d}
                        self._broadcast("COMMIT", commit_content)


    def _handle_commit(self, sender_id, content):
        """Collects COMMIT messages and executes the operation at 2F+1 threshold."""
        v, n, d = content['v'], content['n'], content['d']
        msg_key = (v, n, d)

        # Log the commit message
        if self.state and self.state['v'] == v and self.state['n'] == n and self.state['d'] == d:
            
            if sender_id not in [m['sender'] for m in self.message_log[msg_key] if m['type'] == 'COMMIT']:
                self.message_log[msg_key].append({'type': 'COMMIT', 'sender': sender_id})

                # Count current COMMIT messages (including implicit self-commit)
                commit_count = len([m for m in self.message_log[msg_key] if m['type'] == 'COMMIT']) + 1 # +1 for self
                
                # 1. Check for COMMIT consensus threshold
                if commit_count >= CONSENSUS_THRESHOLD:
                    # Check if operation has already been executed
                    if self.state.get('executed') != n:
                        self.state['executed'] = n
                        print(f"\n[Node {self.id}] Reached COMMIT consensus ({commit_count}/{CONSENSUS_THRESHOLD}). EXECUTING OPERATION: '{self.state['op']}'")
                        print(f"[Node {self.id}] ** RESULT: Ledger updated successfully. **\n")
    
    def run(self):
        """Main thread loop for general maintenance (not strictly necessary for this simple sim)."""
        while not self.stop_event.is_set():
            time.sleep(1) # Keep thread alive
            
    def stop(self):
        self.stop_event.set()
        
def setup_cluster(num_nodes, num_faulty):
    """Initializes all nodes and sets up the cluster references."""
    
    if num_nodes < 3 * num_faulty + 1:
        raise ValueError(f"BFT requirement N >= 3F + 1 failed: {num_nodes} < 3*{num_faulty} + 1.")
        
    nodes = []
    # Create nodes
    for i in range(num_nodes):
        is_faulty = (i > (num_nodes - 1 - num_faulty)) # Make the last F nodes faulty
        node = Node(i, is_faulty)
        nodes.append(node)

    # Distribute cluster references and start threads
    for node in nodes:
        node.set_cluster(nodes)
        node.start()
        
    return nodes

# --- Simulation Execution ---

if __name__ == "__main__":
    
    # Setup N=4 nodes, F=1 faulty node. Consensus = 3.
    try:
        cluster_nodes = setup_cluster(N, F)
        primary_node = cluster_nodes[0]
        
        print("\n--- BFT Consensus Simulation (PBFT) ---")
        print(f"Nodes (N): {N}, Fault Tolerance (F): {F}, Consensus Threshold (2F+1): {CONSENSUS_THRESHOLD}")
        print("-" * 50)
        
        # Primary starts a request (simulates a client query)
        operation_to_commit = "Debit account 123 for $50.00"
        primary_node.start_request(operation_to_commit)
        
        # Wait for all messages to propagate and execution to finish
        time.sleep(3) 
        
    except ValueError as e:
        print(f"Configuration Error: {e}")
    except Exception as e:
        print(f"An error occurred during simulation: {e}")
        
    finally:
        # Cleanup
        for node in cluster_nodes:
            node.stop()
        for node in cluster_nodes:
            node.join()
        
        print("\n--- Simulation Cleanup Complete ---")

## This program provides a clear, simplified simulation of BFT consensus:

##Nodes: Four nodes are created, with Node 0 as the Primary and the last node (Node 3 in this setup) designated as the Faulty (Byzantine) node.

##Phases: The Primary initiates the process with a PRE-PREPARE message. The backups respond by broadcasting PREPARE messages, and upon receiving the required 2F+1 preparations, they move to the COMMIT phase.

##Consensus: Execution only occurs once a node has collected 2F+1 matching COMMIT messages, ensuring that the operation is reliable even with a single Byzantine failure.

##Fault Injection: The faulty node randomly drops messages to simulate unreliable behavior. If the faulty node were to send incorrect digests, the verification step in _handle_pre_prepare would catch it.