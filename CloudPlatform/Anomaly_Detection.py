## Anomaly Detection (Isolation Forest): Monitors threats; detects unusual patterns. Python: Yes, scikit-learn.

## hat's a fantastic idea. Anomaly Detection is crucial for monitoring cloud platform health, detecting security threats, or spotting unusual billing patterns. The Isolation Forest algorithm is highly effective for this because it works by explicitly isolating outliers rather than trying to model normal data, making it very fast and memory-efficient.

## I'll generate the Python program, isolation_forest_detector.py, which simulates a dataset and uses scikit-learn to identify anomalies.

## Here is the file:

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt

# --- 1. Data Generation ---

def generate_synthetic_data():
    """
    Creates a synthetic dataset representing cloud platform metrics (e.g., CPU, Memory)
    with a clear cluster of normal data and distinct outliers (anomalies).
    """
    # 1. Normal Data (High-density cluster)
    rng = np.random.RandomState(42)
    X_normal = 0.3 * rng.randn(100, 2)
    X_normal = np.r_[X_normal + 2, X_normal - 2] # Two tight clusters around (2,2) and (-2,-2)
    
    # 2. Anomalies (Outliers)
    X_outliers = rng.uniform(low=-6, high=6, size=(20, 2))
    
    # Combine data
    X = np.r_[X_normal, X_outliers]
    
    # Create labels: 1 for normal data, -1 for anomalies (convention for Isolation Forest)
    y_true = np.array([1] * 200 + [-1] * 20)
    
    df = pd.DataFrame(X, columns=['CPU_Usage', 'Memory_Util'])
    print(f"Dataset created: {len(df)} samples ({sum(y_true == -1)} anomalies).\n")
    
    return df, y_true

# --- 2. Isolation Forest Implementation ---

def run_isolation_forest(df):
    """
    Trains and uses the Isolation Forest model to detect anomalies.
    """
    # Initialize the model
    # 'contamination' is the expected proportion of outliers in the data. 
    # This value is essential for setting the decision threshold.
    expected_contamination = 20 / len(df) # 20 outliers out of 220 total points
    
    model = IsolationForest(
        n_estimators=100,           # Number of trees in the forest
        max_samples='auto',         # Number of samples to draw to train each tree
        contamination=expected_contamination,
        random_state=42,
        # Setting behaviour='new' silences a deprecation warning in newer sklearn versions
        # behaviour='new'
    )
    
    # Train the model (unsupervised learning)
    model.fit(df)
    
    # Predict the anomaly label (1 = normal, -1 = anomaly)
    df['anomaly_prediction'] = model.predict(df)
    
    # Get the anomaly score (lower score indicates higher likelihood of being an anomaly)
    # The score is defined as -raw_score, so outliers have lower scores (more negative).
    df['anomaly_score'] = model.decision_function(df)
    
    return df

# --- 3. Visualization and Results ---

def display_results(df):
    """Prints the results and visualizes the detected anomalies."""
    
    # Identify the anomalies detected by the model
    anomalies = df[df['anomaly_prediction'] == -1]
    normal_data = df[df['anomaly_prediction'] == 1]

    print("--- Isolation Forest Detection Summary ---")
    print(f"Total Detected Anomalies: {len(anomalies)} (Contamination set to {model.contamination:.3f})")
    print("-" * 40)
    
    # Display the top 5 most severe anomalies (lowest scores)
    top_anomalies = anomalies.sort_values(by='anomaly_score').head(5)
    print("Top 5 Detected Anomalies (Lowest Anomaly Score):")
    print(top_anomalies[['CPU_Usage', 'Memory_Util', 'anomaly_score']])
    print("-" * 40)

    # Visualization (Requires matplotlib)
    try:
        plt.figure(figsize=(10, 6))
        
        # Plot normal data in blue
        plt.scatter(normal_data['CPU_Usage'], normal_data['Memory_Util'], 
                    label='Normal Data (Predicted)', color='blue', alpha=0.6, s=50)
        
        # Plot detected anomalies in red
        plt.scatter(anomalies['CPU_Usage'], anomalies['Memory_Util'], 
                    label='Anomaly (Predicted)', color='red', marker='o', s=100)
        
        # Plot threshold line (optional, useful for interpretation)
        # threshold = model.threshold_
        # plt.axhline(y=threshold, color='green', linestyle='--', label=f'Decision Boundary Score')
        
        plt.title('Isolation Forest Anomaly Detection in Cloud Metrics')
        plt.xlabel('CPU Usage (Normalized)')
        plt.ylabel('Memory Utilization (Normalized)')
        plt.legend()
        plt.grid(True, linestyle=':', alpha=0.5)
        plt.show()
    except Exception as e:
        print(f"\n[INFO] Skipping visualization. Ensure matplotlib is installed if you want to see the plot.")
        print(f"Error details: {e}")


# --- Main Execution ---
if __name__ == "__main__":
    
    # 1. Generate data
    data_df, true_labels = generate_synthetic_data()
    
    # 2. Run the detector
    result_df = run_isolation_forest(data_df)
    
    # 3. Display results
    display_results(result_df)

## I've generated the isolation_forest_detector.py file. It includes:

## A function to create synthetic platform data with clearly defined normal points and anomalies.

## The core logic for initializing, training, and running the Isolation Forest model from scikit-learn.

## Calculations for the anomaly score (a measure of how isolated a point is) and the binary prediction (normal or anomaly).

## A function to display the results, including the top detected anomalies and an optional scatter plot visualization.

## This setup is ideal for detecting outliers in operational metrics like CPU, memory, and network traffic.