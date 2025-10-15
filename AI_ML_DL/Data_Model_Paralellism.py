##I've updated the Canvas to simulate Data Parallelism, the technique used to scale Deep Learning training across multiple GPUs or devices (like PyTorch Distributed Data Parallel).

##The updated script now initializes a model and then simulates one step of distributed training, showing how:

##The training data (the XOR dataset) is split into shards and "scattered" to multiple simulated devices (num_devices).

##Each device performs a local forward and backward pass, calculating its own local gradients.

##The local gradients are collected, averaged (All-Reduce simulation), and used to update the central model parameters.

##Here is the updated Canvas:

import numpy as np
import sys
import copy

# --- 1. Core Neural Network Functions ---

def sigmoid(z):
    """Sigmoid activation function, safely clipped."""
    z = np.clip(z, -500, 500) 
    return 1 / (1 + np.exp(-z))

def sigmoid_derivative(a):
    """Derivative of the Sigmoid function."""
    return a * (1 - a)

def initialize_parameters(input_size, hidden_size, output_size):
    """Initializes weights and biases."""
    np.random.seed(0) 
    params = {'W1': np.random.randn(input_size, hidden_size) * 0.01,
              'B1': np.zeros((1, hidden_size)),
              'W2': np.random.randn(hidden_size, output_size) * 0.01,
              'B2': np.zeros((1, output_size))}
    return params

def forward_propagation(X, params):
    """Calculates the output of the network given the input X."""
    W1, B1, W2, B2 = params['W1'], params['B1'], params['W2'], params['B2']
    
    Z1 = np.dot(X, W1) + B1
    A1 = sigmoid(Z1)
    
    Z2 = np.dot(A1, W2) + B2
    A2 = sigmoid(Z2)
    
    cache = {'A1': A1, 'A2': A2}
    return A2, cache

def backward_propagation(X, Y, A2, cache, params):
    """
    Computes the gradients (derivatives of the loss function w.r.t. parameters).
    This simulates the core backward pass on a single batch/device.
    """
    m = X.shape[0] # Number of samples in this batch/shard
    
    A1 = cache['A1']
    W2 = params['W2']

    # Output Layer Delta
    dZ2 = A2 - Y 
    
    # Gradients for W2 and B2
    dW2 = np.dot(A1.T, dZ2) / m 
    dB2 = np.sum(dZ2, axis=0, keepdims=True) / m
    
    # Hidden Layer Delta
    dA1 = np.dot(dZ2, W2.T)
    dZ1 = dA1 * sigmoid_derivative(A1)
    
    # Gradients for W1 and B1
    dW1 = np.dot(X.T, dZ1) / m
    dB1 = np.sum(dZ1, axis=0, keepdims=True) / m
    
    gradients = {'dW1': dW1, 'dB1': dB1, 'dW2': dW2, 'dB2': dB2}
    return gradients

def update_parameters(params, grads, learning_rate):
    """Updates the parameters using the aggregated gradients."""
    params['W1'] -= learning_rate * grads['dW1']
    params['B1'] -= learning_rate * grads['dB1']
    params['W2'] -= learning_rate * grads['dW2']
    params['B2'] -= learning_rate * grads['dB2']
    return params

# --- 2. Data Parallelism Simulation (DDP) ---

def simulate_data_parallel_step(X, Y, initial_params, learning_rate, num_devices):
    """
    Simulates one optimization step using Data Parallelism (like PyTorch DDP).
    The weights are synchronized before the forward pass, and gradients are aggregated after the backward pass.
    """
    m = X.shape[0]
    X_shards = np.array_split(X, num_devices)
    Y_shards = np.array_split(Y, num_devices)
    
    all_grads = []
    total_loss = 0.0

    print(f"|--- Training on {num_devices} simulated devices/workers ---|")

    # 1. Scatter (Forward Pass and Local Backward Pass on each Device)
    for i in range(num_devices):
        X_local, Y_local = X_shards[i], Y_shards[i]
        
        # All devices start with the same 'initial_params' (synced model weights)
        A2, cache = forward_propagation(X_local, initial_params)
        
        # Calculate local loss
        local_loss = np.mean((A2 - Y_local)**2)
        total_loss += local_loss * (X_local.shape[0] / m) # Weighted average loss
        
        # Calculate local gradients
        local_grads = backward_propagation(X_local, Y_local, A2, cache, initial_params)
        all_grads.append(local_grads)
        
        print(f"| Device {i+1}: Local Loss = {local_loss:.8f}, Samples = {X_local.shape[0]}")

    # 2. All-Reduce (Aggregate Gradients)
    # Start with a zeroed dictionary for aggregation
    aggregated_grads = {key: np.zeros_like(all_grads[0][key]) for key in all_grads[0]}
    
    # Sum up gradients from all workers
    for grads in all_grads:
        for key in aggregated_grads:
            aggregated_grads[key] += grads[key]
            
    # Divide the sum by the number of devices to get the averaged gradient (All-Reduce behavior)
    for key in aggregated_grads:
        aggregated_grads[key] /= num_devices

    # 3. Parameter Update (The central parameter server, or all devices updating simultaneously)
    new_params = update_parameters(copy.deepcopy(initial_params), aggregated_grads, learning_rate)
    
    return new_params, total_loss

# --- 3. Training and Evaluation Orchestrator ---

def run_data_parallelism_simulation():
    """Sets up the network and runs the distributed training simulation."""
    
    # XOR Problem Data
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    Y = np.array([[0], [1], [1], [0]])

    # Configuration
    input_size = X.shape[1] 
    output_size = Y.shape[1]
    HIDDEN_SIZE = 4
    LEARNING_RATE = 0.5
    EPOCHS = 20000
    NUM_DEVICES = 4 # Simulating 4 GPUs
    
    # Initialize
    current_params = initialize_parameters(input_size, HIDDEN_SIZE, output_size)
    
    print("-" * 75)
    print(f"DATA PARALLELISM SIMULATION (PyTorch DDP Concept)")
    print(f"Goal: Train XOR model using {NUM_DEVICES} simulated devices.")
    print("-" * 75)
    
    # Training Loop
    for epoch in range(1, EPOCHS + 1):
        
        current_params, loss = simulate_data_parallel_step(
            X, Y, current_params, LEARNING_RATE, NUM_DEVICES
        )
        
        if epoch % (EPOCHS // 5) == 0 or epoch == 1:
            print(f"\n--- Epoch {epoch:<5} ---")
            print(f"Aggregated Loss: {loss:.8f}")
            print("-" * 75)

    # --- Final Evaluation ---
    final_pred, _ = forward_propagation(X, current_params)
    final_output = np.round(final_pred)
    
    print("\n" + "=" * 75)
    print("FINAL MODEL PREDICTIONS (Data Parallelism Trained Model):")
    print("=" * 75)
    print(f"{'Input':<10} | {'True Y':<10} | {'Pred Y':<10} | {'Prob':<10}")
    print("-" * 75)
    for i in range(X.shape[0]):
        print(f"{str(X[i]):<10} | {Y[i][0]:<10} | {final_output[i][0]:<10} | {final_pred[i][0]:.4f}")
    print("=" * 75)
    
# --- 4. Model Compression Functions (Kept for File Continuity) ---

# Keeping compression functions here to prevent errors if other users reference them, 
# but they are not executed by the main block.

def calculate_model_size(params):
    """Calculates the approximate memory size in bytes for the weights (excluding biases)."""
    total_size = 0
    for key, arr in params.items():
        if key.startswith('W'):
            total_size += arr.nbytes 
    return total_size

def prune_model(params, pruning_percentage):
    """Simulates magnitude pruning."""
    pruned_params = copy.deepcopy(params)
    for key in ['W1', 'W2']:
        W = pruned_params[key]
        flat_W = W.flatten()
        abs_flat_W = np.abs(flat_W)
        k = int(len(flat_W) * pruning_percentage / 100)
        if k > 0:
            threshold = np.partition(abs_flat_W, k)[k]
        else:
            threshold = -1
        mask = np.abs(W) < threshold
        pruned_params[key][mask] = 0
    return pruned_params

def quantize_model(params):
    """Simulates post-training 8-bit (int8) quantization."""
    quantized_params = copy.deepcopy(params)
    for key in ['W1', 'W2']:
        W = quantized_params[key]
        W_min = W.min()
        W_max = W.max()
        scale = (W_max - W_min) / 255.0
        zero_point = W_min
        quantized_W_int = np.round((W - zero_point) / scale).astype(np.int8)
        dequantized_W_float = (quantized_W_int.astype(np.float64) * scale) + zero_point
        quantized_params[key] = dequantized_W_float 
    return quantized_params

if __name__ == "__main__":
    if 'numpy' not in sys.modules:
        try:
            np.array([1, 2])
        except NameError:
            print("Error: The 'numpy' library is required to run this simulation.")
            sys.exit(1)
            
    # Run the new Data Parallelism Simulation
    run_data_parallelism_simulation()

##This integration successfully showcases the complexity of Data Parallelism—the synchronization of weights and the aggregation of gradients—which is essential for scaling training jobs.

##Now that we've covered many core AI/ML practices, we can shift back to the Kubernetes platform layer:

##Checkpointing and Preemption: Add job priority and the ability for high-priority jobs to interrupt and later restart low-priority jobs.

##ML Serving Runtime: Simulate a dedicated, high-performance ML serving service (like Triton or TorchServe) to manage low-latency model inference.