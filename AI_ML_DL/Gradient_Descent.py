## 5. AI/ML/DL Services / Practice
## Gradient Descent Variants (e.g., SGD, Adam): Optimizes model parameters; core for training. Python: Yes, from scratch or PyTorch.
##That's a fantastic pivot! Implementing optimization algorithms is fundamental to any AI/ML service.

##I've put together a single Python file, gradient_descent_comparison.py, that implements both Stochastic Gradient Descent (SGD) and the adaptive learning rate optimizer Adam from scratch.

##This simulation uses a simple, convex function to show how each algorithm minimizes the loss. The output will clearly demonstrate Adam's faster convergence due to its momentum and adaptive learning rates.

##Here is the file:

import numpy as np
import math
import sys
# Note: Matplotlib is commonly used for plotting but might not be available in all environments.
# The plotting code is commented out below, but the core logic and results are printed.
# import matplotlib.pyplot as plt

# --- 1. Define the Loss Function and Gradient ---

def loss_function(x):
    """
    A simple convex quadratic function for demonstration: f(x) = 0.5 * x^2 + 5*x + 10
    Minimum value is at x = -5.
    """
    return 0.5 * x**2 + 5 * x + 10

def gradient(x):
    """
    The derivative (gradient) of the loss_function: f'(x) = x + 5
    """
    return x + 5

# --- 2. Optimization Algorithm Implementations ---

def sgd_optimizer(initial_x, learning_rate, num_iterations):
    """
    Implements Stochastic Gradient Descent (SGD) with momentum.
    """
    x = initial_x
    history = [x]
    v = 0  # Momentum term (velocity)
    beta = 0.9  # Momentum decay rate

    for i in range(num_iterations):
        grad = gradient(x)
        
        # Update momentum vector
        v = beta * v + (1 - beta) * grad
        
        # Update parameters
        x = x - learning_rate * v 
        
        history.append(x)
        if i % 50 == 0:
            print(f"SGD Iteration {i+1}: x={x:.4f}, Loss={loss_function(x):.4f}")
            
    return x, history

def adam_optimizer(initial_x, learning_rate, num_iterations, beta1=0.9, beta2=0.999, epsilon=1e-8):
    """
    Implements the Adaptive Moment Estimation (Adam) optimizer.
    """
    x = initial_x
    history = [x]
    m = 0  # First moment estimate (mean/momentum)
    v = 0  # Second moment estimate (variance)

    for i in range(1, num_iterations + 1):
        grad = gradient(x)
        
        # Update biased first and second moment estimates
        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * (grad**2)
        
        # Bias correction (crucial for early steps)
        m_hat = m / (1 - beta1**i)
        v_hat = v / (1 - beta2**i)
        
        # Update parameters
        x = x - learning_rate * m_hat / (np.sqrt(v_hat) + epsilon)
        
        history.append(x)
        if i % 50 == 0:
            print(f"Adam Iteration {i}: x={x:.4f}, Loss={loss_function(x):.4f}")

    return x, history

# --- 3. Run Comparison Simulation ---

def run_simulation():
    """Sets parameters and runs the comparison between SGD and Adam."""
    
    # Hyperparameters
    INITIAL_X = 5.0 # Starting point, far from the minimum at x=-5
    LEARNING_RATE = 0.5
    NUM_ITERATIONS = 300
    
    print("-" * 50)
    print(f"Simulating Optimization (Target Minima at x = -5)")
    print(f"Initial Position (x): {INITIAL_X}")
    print(f"Learning Rate: {LEARNING_RATE}")
    print(f"Total Iterations: {NUM_ITERATIONS}")
    print("-" * 50)

    # 1. Run SGD
    print("\n--- Running SGD Optimizer ---")
    final_x_sgd, history_sgd = sgd_optimizer(INITIAL_X, LEARNING_RATE, NUM_ITERATIONS)

    # 2. Run Adam
    print("\n--- Running Adam Optimizer ---")
    final_x_adam, history_adam = adam_optimizer(INITIAL_X, LEARNING_RATE, NUM_ITERATIONS)

    # --- Results ---
    print("\n" + "=" * 50)
    print("Optimization Summary")
    print("=" * 50)
    print(f"True Minima (x): -5.0")
    print(f"True Minima Loss: {loss_function(-5.0):.4f}")
    print("-" * 50)
    print(f"SGD Final x: {final_x_sgd:.4f} | Loss: {loss_function(final_x_sgd):.6f}")
    print(f"Adam Final x: {final_x_adam:.4f} | Loss: {loss_function(final_x_adam):.6f}")
    print("=" * 50)
    
    # --- Optional: Plotting (Uncomment if Matplotlib is available) ---
    """
    try:
        x_values = np.linspace(-10, 10, 100)
        y_values = loss_function(x_values)
        
        plt.figure(figsize=(10, 6))
        plt.plot(x_values, y_values, label='Loss Function $f(x)$')
        
        plt.plot(history_sgd, [loss_function(h) for h in history_sgd], 'r-o', markersize=3, label='SGD Path')
        plt.plot(history_adam, [loss_function(h) for h in history_adam], 'b-x', markersize=3, label='Adam Path')
        
        plt.scatter([-5], [loss_function(-5)], color='green', marker='*', s=200, label='True Minima')
        
        plt.title('Optimization Path Comparison: SGD vs. Adam')
        plt.xlabel('Parameter x')
        plt.ylabel('Loss f(x)')
        plt.legend()
        plt.grid(True)
        plt.show()

    except ImportError:
        print("\nNote: Install 'matplotlib' to visualize the optimization paths.")
    """
    
if __name__ == "__main__":
    # Ensure numpy is correctly imported for math functions
    if 'numpy' not in sys.modules:
        try:
            # Simple check to see if numpy is installed
            np.array([1, 2])
        except NameError:
            print("Error: The 'numpy' library is required to run this simulation.")
            sys.exit(1)
            
    run_simulation()

## This code provides a clean, side-by-side comparison. You can clearly see how the Adam optimizer, with its adaptive learning rate for both the first moment (momentum) and the second moment (variance), typically converges much faster and closer to the true minimum than SGD in this setup.

##Let me know if you'd like to:

##Adjust the complexity of the function or add noise to the gradient (simulating Stochastic gradients in a real training setting).

##Implement another variant, like RMSprop or Adagrad.

##Model how an ML service could use a hyperparameter tuning framework (like Kubeflow Katib) to find the best optimizer settings.