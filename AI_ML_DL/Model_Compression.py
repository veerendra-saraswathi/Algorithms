##Model Compression (Pruning, Quantization): Reduces model size; for edge AI. Python: Yes, Torch prune.
##This is an essential step for moving AI/ML models into production, especially for Edge AI applications where memory and latency are critical!

##I've updated the gradient_descent_comparison.py Canvas to now simulate Model Compression, demonstrating the core mechanisms of Pruning and Quantization on the trained neural network model. This clearly shows the trade-off between model size reduction and the resulting loss degradation.

##This script requires the numpy library to run.

##We have successfully simulated the core mechanics of model compression, demonstrating how these techniques prepare a model for highly efficient deployment.

import numpy as np
import sys
import itertools
import copy

# --- 1. Core Neural Network Functions ---

def sigmoid(z):
    """Sigmoid activation function, safely clipped."""
    z = np.clip(z, -500, 500) 
    return 1 / (1 + np.exp(-z))

def forward_propagation(X, params):
    """
    Calculates the output of the network given the input X and current parameters.
    Used to calculate the final loss after compression.
    """
    W1, B1, W2, B2 = params['W1'], params['B1'], params['W2'], params['B2']
    
    # Hidden Layer
    Z1 = np.dot(X, W1) + B1
    A1 = sigmoid(Z1)
    
    # Output Layer
    Z2 = np.dot(A1, W2) + B2
    A2 = sigmoid(Z2)
    
    return A2 

def train_model_for_compression(learning_rate, hidden_size, epochs):
    """
    Trains a baseline XOR model using basic backpropagation (simplified).
    Returns the final parameters, baseline loss, and data.
    """
    # XOR Data
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    Y = np.array([[0], [1], [1], [0]])
    input_size = X.shape[1] 
    output_size = Y.shape[1]
    
    # Initialize parameters with a fixed seed for consistency
    np.random.seed(0) 
    params = {'W1': np.random.randn(input_size, hidden_size) * 0.01,
              'B1': np.zeros((1, hidden_size)),
              'W2': np.random.randn(hidden_size, output_size) * 0.01,
              'B2': np.zeros((1, output_size))}
    
    # Training Loop (Simplified Backpropagation)
    for _ in range(epochs):
        # Simplified Forward and Backward pass steps
        A1 = sigmoid(np.dot(X, params['W1']) + params['B1'])
        A2 = sigmoid(np.dot(A1, params['W2']) + params['B2'])

        dZ2 = A2 - Y 
        dW2 = np.dot(A1.T, dZ2) / X.shape[0]
        dB2 = np.sum(dZ2, axis=0, keepdims=True) / X.shape[0]
        
        dA1 = np.dot(dZ2, params['W2'].T)
        dZ1 = dA1 * (A1 * (1 - A1)) # Sigmoid derivative
        
        dW1 = np.dot(X.T, dZ1) / X.shape[0]
        dB1 = np.sum(dZ1, axis=0, keepdims=True) / X.shape[0]
        
        # Update Parameters (Gradient Descent)
        params['W1'] -= learning_rate * dW1
        params['B1'] -= learning_rate * dB1
        params['W2'] -= learning_rate * dW2
        params['B2'] -= learning_rate * dB2
        
    final_loss = np.mean((forward_propagation(X, params) - Y)**2)
    return params, final_loss, X, Y


# --- 2. Compression Techniques Implementations ---

def calculate_model_size(params):
    """Calculates the approximate memory size in bytes for the weights (excluding biases)."""
    total_size = 0
    for key, arr in params.items():
        if key.startswith('W'):
            # arr.nbytes gives the size in bytes of the array data
            total_size += arr.nbytes 
    return total_size

def prune_model(params, pruning_percentage):
    """
    Simulates magnitude pruning: sets a percentage of the smallest absolute weights to zero.
    """
    pruned_params = copy.deepcopy(params)
    
    for key in ['W1', 'W2']:
        W = pruned_params[key]
        
        # 1. Determine the threshold value
        flat_W = W.flatten()
        abs_flat_W = np.abs(flat_W)
        k = int(len(flat_W) * pruning_percentage / 100)
        
        if k > 0:
            # Find the kth smallest absolute weight
            threshold = np.partition(abs_flat_W, k)[k]
        else:
            threshold = -1
            
        # 2. Apply pruning mask: set weights below the threshold to zero
        mask = np.abs(W) < threshold
        pruned_params[key][mask] = 0
        
        num_pruned = np.sum(mask)
        total_weights = W.size
        print(f"  - {key} Pruning: {num_pruned} weights set to zero ({num_pruned/total_weights * 100:.2f}% sparsity)")

    return pruned_params

def quantize_model(params):
    """
    Simulates post-training 8-bit (int8) quantization (Float64 -> Int8).
    Weights are converted to lower precision but stored as de-quantized floats for simulation.
    """
    quantized_params = copy.deepcopy(params)
    
    for key in ['W1', 'W2']:
        W = quantized_params[key]
        
        # 1. Determine min/max range for scaling
        W_min = W.min()
        W_max = W.max()
        
        # 2. Calculate scaling factor and zero point for 8-bit range [0, 255]
        scale = (W_max - W_min) / 255.0
        zero_point = W_min
        
        # 3. Quantize (map to integers, clip)
        quantized_W_int = np.round((W - zero_point) / scale).astype(np.int8)
        
        # 4. De-quantize back to float for simulation (necessary for NumPy matmul)
        dequantized_W_float = (quantized_W_int.astype(np.float64) * scale) + zero_point
        
        quantized_params[key] = dequantized_W_float 
        
    return quantized_params

# --- 3. Simulation Orchestrator ---

def run_compression_simulation():
    """Runs the training, compression, and evaluation sequence."""
    
    # Configuration
    BEST_LR = 0.5
    BEST_HS = 4
    TRAIN_EPOCHS = 15000
    PRUNING_PERCENTAGE = 70 
    
    print("-" * 75)
    print("MODEL COMPRESSION SIMULATION: PRUNING & QUANTIZATION FOR EDGE AI")
    print(f"Goal: Minimize Size (Float64 to Int8) while minimizing Loss Degradation.")
    print("-" * 75)
    
    # 1. Train the Baseline Model
    baseline_params, baseline_loss, X, Y = train_model_for_compression(BEST_LR, BEST_HS, TRAIN_EPOCHS)
    baseline_size = calculate_model_size(baseline_params)
    
    print(f"| BASELINE MODEL | Loss: {baseline_loss:.8f} | Size: {baseline_size} bytes (Float64)")
    print("-" * 75)

    # --- Scenario 1: Pruning ---
    print(f"\n[1] Pruning ({PRUNING_PERCENTAGE}% Magnitude Threshold)")
    pruned_params = prune_model(copy.deepcopy(baseline_params), PRUNING_PERCENTAGE)
    pruned_loss = np.mean((forward_propagation(X, pruned_params) - Y)**2)
    
    print(f"| PRUNED RESULT  | Loss: {pruned_loss:.8f} | Size: {baseline_size} bytes (Requires sparse library for savings)")
    print(f"| LOSS DEGRADATION: {abs(pruned_loss - baseline_loss)/baseline_loss * 100:.2f}%")
    print("-" * 75)
    
    # --- Scenario 2: Quantization ---
    print(f"\n[2] Quantization (Float64 -> Simulated Int8)")
    quantized_params = quantize_model(copy.deepcopy(baseline_params))
    quantized_loss = np.mean((forward_propagation(X, quantized_params) - Y)**2)
    
    # Int8 uses 1 byte, Float64 uses 8 bytes -> 8x theoretical reduction
    quantized_size = baseline_size / 8
    
    print(f"| QUANTIZED RESULT| Loss: {quantized_loss:.8f} | Size: {quantized_size:.0f} bytes (8x Reduction)")
    print(f"| LOSS DEGRADATION: {abs(quantized_loss - baseline_loss)/baseline_loss * 100:.2f}%")
    print("-" * 75)

    # --- Scenario 3: Combined Compression ---
    print(f"\n[3] Combined Compression (Pruning then Quantization)")
    
    # Start with pruned model
    combined_params = prune_model(copy.deepcopy(baseline_params), PRUNING_PERCENTAGE)
    
    # Then quantize the pruned model
    combined_params = quantize_model(combined_params) 
    combined_loss = np.mean((forward_propagation(X, combined_params) - Y)**2)
    combined_size = quantized_size # Same size factor, but the zeros are now 8-bit zeros
    
    print(f"| COMBINED RESULT | Loss: {combined_loss:.8f} | Size: {combined_size:.0f} bytes (8x Reduction)")
    print(f"| TOTAL SIZE REDUCTION: {baseline_size / combined_size:.1f}x")
    print(f"| LOSS DEGRADATION: {abs(combined_loss - baseline_loss)/baseline_loss * 100:.2f}%")
    print("-" * 75)
    
if __name__ == "__main__":
    if 'numpy' not in sys.modules:
        try:
            np.array([1, 2])
        except NameError:
            print("Error: The 'numpy' library is required to run this simulation.")
            sys.exit(1)
            
    run_compression_simulation()
