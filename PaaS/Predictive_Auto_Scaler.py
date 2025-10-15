##Predictive Auto-Scaling (ARIMA) Simulation
##This program simulates a system that trains an ARIMA model on historical usage data to predict the load 3 hours into the future, enabling proactive resource allocation.
import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
import warnings
warnings.filterwarnings("ignore") # Suppress warnings related to ARIMA convergence

# --- Configuration ---
HOURS_TO_PREDICT = 3        # How far into the future we forecast the load (lead time)
SCALE_UP_LOAD_THRESHOLD = 500 # If predicted load (e.g., Requests/s) exceeds this, scale up
SCALE_DOWN_LOAD_THRESHOLD = 200 # If predicted load drops below this, scale down

# Define how many units (e.g., pods/VMs) we scale by
SCALE_STEP = 2
MIN_REPLICAS = 4
MAX_REPLICAS = 12

# --- Synthetic Data Generation ---
def generate_historical_data():
    """Generates synthetic hourly request rate data with a general trend."""
    
    # Create an hourly index for 30 days
    date_rng = pd.date_range(start='2024-01-01', end='2024-01-30', freq='H')
    
    # Create a base trend (e.g., slow growth)
    base_load = np.linspace(250, 450, len(date_rng))
    
    # Add daily seasonality (higher load during working hours)
    daily_seasonality = np.sin(np.arange(len(date_rng)) / 24 * 2 * np.pi) * 80
    
    # Add random noise
    noise = np.random.normal(0, 30, len(date_rng))
    
    # Combine components to get the final load (Requests/second)
    request_rate = (base_load + daily_seasonality + noise).astype(int)
    
    # Package into a Pandas Series for time-series modeling
    data = pd.Series(request_rate, index=date_rng)
    
    # Ensure all rates are positive
    data[data < 100] = 100 
    
    return data

def train_and_predict_arima(history_data, steps):
    """
    Trains an ARIMA model on historical data and forecasts future load.

    Args:
        history_data (pd.Series): The time series data to train on.
        steps (int): Number of steps (hours) to forecast.

    Returns:
        int: The highest predicted load during the forecast window.
    """
    # 1. Define ARIMA Order (p, d, q)
    # This needs complex tuning in production, but (5, 1, 0) is a common starting point:
    # p=5: 5 auto-regressive lags (relying on the last 5 observations)
    # d=1: 1st order differencing (to remove trend and make the series stationary)
    # q=0: 0 moving-average terms
    order = (5, 1, 0)
    
    print(f"[ARIMA] Training model with order {order} on {len(history_data)} data points...")

    try:
        # 2. Fit the model
        model = ARIMA(history_data, order=order)
        model_fit = model.fit()
        
        # 3. Predict the future values
        # forecast(steps) returns the predicted values for the next 'steps' time periods
        forecast_results = model_fit.forecast(steps=steps)
        
        # We are interested in the highest predicted load during the forecast window
        max_predicted_load = int(np.ceil(forecast_results.max()))
        
        return max_predicted_load
    
    except Exception as e:
        print(f"Error during ARIMA training/forecasting: {e}")
        return 0 # Return 0 or current max load to prevent incorrect scaling


def predictive_scaling_engine(current_replicas, historical_data):
    """
    Predictive Auto-Scaling Logic based on forecasted load.
    """
    print("--- Predictive Scaling Cycle ---")
    
    # 1. Predict Future Load
    predicted_load = train_and_predict_arima(historical_data, HOURS_TO_PREDICT)
    
    print(f"[Forecast] Prediction for next {HOURS_TO_PREDICT} hours: Max Load = {predicted_load} Req/s")

    recommended_replicas = current_replicas
    action_taken = "NO ACTION (Load within operating range)"

    # 2. Scaling Decision Logic
    
    # Check for SCALE UP condition
    if predicted_load > SCALE_UP_LOAD_THRESHOLD:
        if current_replicas < MAX_REPLICAS:
            new_replicas = min(current_replicas + SCALE_STEP, MAX_REPLICAS)
            action_taken = f"SCALE UP PROACTIVE: Predicted load ({predicted_load}) > {SCALE_UP_LOAD_THRESHOLD}. Scaling to {new_replicas}."
            recommended_replicas = new_replicas
        else:
            action_taken = f"ALERT: Load predicted to be high ({predicted_load}), but MAX capacity reached."

    # Check for SCALE DOWN condition (Only if load is low AND current capacity is high)
    elif predicted_load < SCALE_DOWN_LOAD_THRESHOLD and current_replicas > MIN_REPLICAS:
        new_replicas = max(current_replicas - SCALE_STEP, MIN_REPLICAS)
        action_taken = f"SCALE DOWN PROACTIVE: Predicted load ({predicted_load}) < {SCALE_DOWN_LOAD_THRESHOLD}. Scaling to {new_replicas}."
        recommended_replicas = new_replicas
    
    # 3. Output Result
    print(f"[Decision] Current Replicas: {current_replicas} -> Recommended: {recommended_replicas}")
    print(f"[Action] {action_taken}")
    
    return recommended_replicas

# --- Simulation Execution ---

# Generate the historical data representing the past few weeks
historical_requests = generate_historical_data()
print(f"Data Generation: Created {len(historical_requests)} hours of historical data.")

# Initial state of the system
current_replicas = MIN_REPLICAS

# --- Scenario 1: Initial state, no scaling needed ---
print("\n" + "="*50)
print("SCENARIO 1: Stable Load (Expected No Scaling)")
current_replicas = predictive_scaling_engine(current_replicas, historical_requests[:600]) 
# Using a subset of history where load is still low-mid

# --- Scenario 2: High load approaching, requiring scale up ---
print("\n" + "="*50)
print("SCENARIO 2: Peak Load Approaching (Expected Scale Up)")
# Use the full history, where the trend pushes the prediction over the threshold
current_replicas = predictive_scaling_engine(current_replicas, historical_requests) 

# --- Scenario 3: Load dropping (Expected Scale Down) ---
print("\n" + "="*50)
print("SCENARIO 3: Low Load Period (Expected Scale Down)")
# Simulate a new training cycle with only recent, low-load data
low_load_history = historical_requests.tail(24) 
# Artificially modify the latest data to simulate a persistent drop below 200 threshold
low_load_history = low_load_history.apply(lambda x: min(x, 180)) 

# Assume system scaled up in previous step, now trying to scale down
current_replicas = MAX_REPLICAS 
current_replicas = predictive_scaling_engine(current_replicas, low_load_history)

## Summary of the Program
##Data Generation: The script first creates synthetic time-series data using Pandas, simulating hourly request rates with daily seasonality and a growing trend.

##train_and_predict_arima:

##It defines the ARIMA order (p, d, q).

##It fits the model (model.fit()) to the historical data.

##It generates a forecast() for the specified number of steps (HOURS_TO_PREDICT).

##Crucially, it returns the maximum predicted load during that forecast window.

##predictive_scaling_engine:

##This function receives the predicted maximum load.

##If the predicted load is above the SCALE_UP_LOAD_THRESHOLD, the algorithm recommends increasing current_replicas proactively before the peak hits.

##If the predicted load is below the SCALE_DOWN_LOAD_THRESHOLD and the system is not at its MIN_REPLICAS, it recommends scaling down to save resources during the anticipated low-demand period.

##Note: For a real-world implementation, the ARIMA parameters (p, d, q) would need extensive tuning and cross-validation (often using tools like pmdarima for auto-selection) to ensure accuracy. The Python code above is a functional representation of the algorithm's decision-making process.