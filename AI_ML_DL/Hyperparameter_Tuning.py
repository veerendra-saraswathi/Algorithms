##Hyperparameter Tuning (Grid Search, Bayesian Optimization): Fine-tunes models; automates experiments. Python: Yes, Optuna/Hyperopt.
##I'd be happy to integrate the logic for Hyperparameter Tuning into your deep learning simulation!

##I will update the Neural Network Backpropagation Simulation Canvas (gradient_descent_comparison.py) to implement a Grid Search over two critical hyperparameters: the learning rate and the number of hidden units. This demonstrates how a model's performance is automatically fine-tuned.

##The updated Canvas is below.

import numpy as np
import sys
import itertools

# --- 1. Activation Functions ---

def sigmoid(z):
    """
    The Sigmoid activation function. Used to introduce non-linearity.
    """
    # Use np.clip to prevent overflow warnings from np.exp(-z) for large negative z
    z = np.clip(z, -500, 500) 
    return 1 / (1 + np.exp(-z))

def sigmoid_derivative(a):
    """
    The derivative of the Sigmoid function, calculated from the activated output (a).
    Crucial for the chain rule in the backward pass.
    """
    return a * (1 - a)

# --- 2. Network Initialization ---

def initialize_parameters(input_size, hidden_size, output_size):
    """
    Initializes weights (W) with small random values and biases (B) to zeros.
    The size of the matrices must be correct for matrix multiplication.
    """
    # Note: We must re-seed inside the tuning function to ensure different initializations
    # based on the search iteration, but we keep it here for the function's scope.
    np.random.seed() 

    # W1: (input_size, hidden_size), B1: (1, hidden_size)
    W1 = np.random.randn(input_size, hidden_size) * 0.01
    B1 = np.zeros((1, hidden_size))
    
    # W2: (hidden_size, output_size), B2: (1, output_size)
    W2 = np.random.randn(hidden_size, output_size) * 0.01
    B2 = np.zeros((1, output_size))
    
    return {'W1': W1, 'B1': B1, 'W2': W2, 'B2': B2}

# --- 3. Forward Propagation ---

def forward_propagation(X, params):
    """
    Calculates the output of the network given the input X and current parameters.
    Saves intermediate values in a 'cache' for the backward pass.
    """
    W1, B1, W2, B2 = params['W1'], params['B1'], params['W2'], params['B2']
    
    # Hidden Layer (Z1 is the linear combination, A1 is the activated output)
    Z1 = np.dot(X, W1) + B1
    A1 = sigmoid(Z1)
    
    # Output Layer
    Z2 = np.dot(A1, W2) + B2
    A2 = sigmoid(Z2) # Final prediction (Y_hat)
    
    cache = {'Z1': Z1, 'A1': A1, 'Z2': Z2, 'A2': A2}
    return A2, cache

# --- 4. Backpropagation (The Core Algorithm) ---

def backward_propagation(X, Y, A2, cache, params):
    """
    Computes the gradients (derivatives of the loss function w.r.t. parameters).
    This is where the magic of the chain rule happens.
    """
    m = X.shape[0] # Number of training examples
    
    # Unpack cache and parameters
    A1 = cache['A1']
    W2 = params['W2']

    # Step 1: Output Layer Delta (dZ2)
    # The error (dA2) is the difference between prediction (A2) and true labels (Y)
    dZ2 = A2 - Y 
    
    # Step 2: Compute Gradients for W2 and B2
    # dW2: gradient for output weights
    dW2 = np.dot(A1.T, dZ2) / m 
    # dB2: gradient for output biases
    dB2 = np.sum(dZ2, axis=0, keepdims=True) / m
    
    # Step 3: Hidden Layer Delta (dZ1)
    # The error propagates back through W2 and the sigmoid derivative of A1
    dA1 = np.dot(dZ2, W2.T)
    dZ1 = dA1 * sigmoid_derivative(A1)
    
    # Step 4: Compute Gradients for W1 and B1
    # dW1: gradient for hidden weights
    dW1 = np.dot(X.T, dZ1) / m
    # dB1: gradient for hidden biases
    dB1 = np.sum(dZ1, axis=0, keepdims=True) / m
    
    gradients = {'dW1': dW1, 'dB1': dB1, 'dW2': dW2, 'dB2': dB2}
    return gradients

# --- 5. Parameter Update (Gradient Descent) ---

def update_parameters(params, grads, learning_rate):
    """
    Updates the parameters using the calculated gradients and the learning rate.
    This step performs the Gradient Descent optimization.
    """
    params['W1'] -= learning_rate * grads['dW1']
    params['B1'] -= learning_rate * grads['dB1']
    params['W2'] -= learning_rate * grads['dW2']
    params['B2'] -= learning_rate * grads['dB2']
    return params

# --- 6. Training and Evaluation Function ---

def train_and_evaluate_model(learning_rate, hidden_size, epochs):
    """
    Runs the training loop for a given set of hyperparameters and returns the final loss.
    """
    
    # XOR Problem Data (Non-linear, requires hidden layer)
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    Y = np.array([[0], [1], [1], [0]])

    # Network configuration
    input_size = X.shape[1] 
    output_size = Y.shape[1]
    
    # Initialize parameters for this run
    params = initialize_parameters(input_size, hidden_size, output_size)
    
    # Main Training Loop
    final_loss = 0.0
    for i in range(epochs):
        # Forward Pass
        A2, cache = forward_propagation(X, params)
        
        # Calculate Loss (Mean Squared Error)
        loss = np.mean((A2 - Y)**2)
        final_loss = loss # Keep track of the last computed loss
        
        # Backward Pass (Backpropagation)
        gradients = backward_propagation(X, Y, A2, cache, params)
        
        # Update Parameters (Gradient Descent)
        params = update_parameters(params, gradients, learning_rate)
        
    return final_loss, params


# --- 7. Hyperparameter Tuning (Grid Search) ---

def run_grid_search():
    """
    Performs a simple Grid Search over defined hyperparameter spaces.
    """
    
    # Define the search space
    LR_SPACE = [0.1, 0.5, 1.0]           # Learning Rates to test
    HS_SPACE = [2, 4, 8]                 # Hidden Layer Sizes to test
    EPOCHS = 5000                        # Fixed for all runs
    
    best_loss = float('inf')
    best_params = {}
    
    print("-" * 60)
    print("HYPERPARAMETER TUNING: GRID SEARCH")
    print(f"Searching LR: {LR_SPACE}, Hidden Sizes: {HS_SPACE}")
    print(f"Total Runs: {len(LR_SPACE) * len(HS_SPACE)}")
    print("-" * 60)
    
    # Iterate through all combinations
    for lr, hs in itertools.product(LR_SPACE, HS_SPACE):
        print(f"| RUN: LR={lr:<4} | HS={hs:<2} |", end=' ')
        
        # Run training
        try:
            loss, params = train_and_evaluate_model(lr, hs, EPOCHS)
            
            # Record results
            if loss < best_loss:
                best_loss = loss
                best_params = {'learning_rate': lr, 'hidden_size': hs}
                print(f"LOSS={loss:.6f} <--- NEW BEST")
            else:
                print(f"LOSS={loss:.6f}")
                
        except Exception as e:
            print(f"ERROR: Failed to run with LR={lr}, HS={hs}. {e}")
            
    # Final Evaluation and Reporting
    if best_params:
        print("\n" + "=" * 60)
        print("BEST HYPERPARAMETERS FOUND:")
        print("=" * 60)
        print(f"Learning Rate (LR): {best_params['learning_rate']}")
        print(f"Hidden Size (HS): {best_params['hidden_size']}")
        print(f"Final Loss: {best_loss:.6f}")
        
        # Run the final best model one last time for prediction output
        print("\n--- Final Model Prediction Check ---")
        final_loss, final_params = train_and_evaluate_model(
            best_params['learning_rate'], 
            best_params['hidden_size'], 
            EPOCHS * 2 # Train a bit longer for stability
        )
        
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        Y = np.array([[0], [1], [1], [0]])
        final_pred, _ = forward_propagation(X, final_params)
        final_output = np.round(final_pred)
        
        print(f"{'Input':<10} | {'True Y':<10} | {'Pred Y':<10} | {'Prob':<10}")
        print("-" * 60)
        for i in range(X.shape[0]):
            print(f"{str(X[i]):<10} | {Y[i][0]:<10} | {final_output[i][0]:<10} | {final_pred[i][0]:.4f}")
        print("=" * 60)
        
    else:
        print("\nGrid search failed to find any valid parameters.")

if __name__ == "__main__":
    # Ensure numpy is installed
    if 'numpy' not in sys.modules:
        try:
            np.array([1, 2])
        except NameError:
            print("Error: The 'numpy' library is required to run this simulation.")
            sys.exit(1)
            
    run_grid_search()

## 've successfully updated the Canvas to perform a Grid Search, which is a fundamental method of hyperparameter tuning. It automatically explores different combinations of learning rates and hidden layer sizes, selecting the configuration that results in the lowest final loss.

##To take this a step further toward production-grade ML practices, we could:

##Implement Bayesian Optimization: Use a specialized library (like Optuna or Hyperopt, if available) to show how tuning can be done more efficiently and intelligently than with a simple grid search.

##Model Hyperparameter Tuning Service: Tie this ML component back to the Kubernetes platform simulation by modeling how a service like Kubeflow Katib manages these experiments across a cluster.
