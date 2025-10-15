##Ensemble Methods (Random Forest, Boosting): Combines models for better accuracy; used in predictive services. Python: Yes, scikit-learn.
##I see you're ready to switch focus to Ensemble Methods! These techniques are crucial in production AI/ML services because they combine the predictions of multiple models to achieve superior accuracy and robustness compared to any single model.

##I've updated the Canvas file, replacing the gradient descent simulation with a script that demonstrates and compares a base model (Decision Tree) against two powerful ensemble techniques: Random Forest (Bagging) and Gradient Boosting (Boosting).
import numpy as np
import sys
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score

# --- 1. Data Generation ---

def generate_data():
    """Generates a synthetic dataset for binary classification."""
    # Using make_classification for a complex, non-linearly separable dataset
    X, y = make_classification(
        n_samples=500, 
        n_features=10, 
        n_informative=5, 
        n_redundant=0, 
        n_clusters_per_class=1, 
        random_state=42
    )
    # Split data into training and testing sets
    return train_test_split(X, y, test_size=0.3, random_state=42)

# --- 2. Model Training and Evaluation ---

def evaluate_model(name, model, X_train, y_train, X_test, y_test):
    """Trains a model and returns its test accuracy."""
    print(f"[{name}] Training...")
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    return accuracy

def run_ensemble_comparison():
    """Runs the comparison between a base model, Random Forest, and Gradient Boosting."""
    
    # Load and split data
    X_train, X_test, y_train, y_test = generate_data()
    print("-" * 60)
    print("Ensemble Methods Comparison Simulation (Classification)")
    print(f"Dataset Size: {len(X_train) + len(X_test)} samples (10 features)")
    print(f"Training Samples: {len(X_train)}, Testing Samples: {len(X_test)}")
    print("-" * 60)

    results = {}
    
    # --- Base Model: Decision Tree ---
    # A single, relatively simple model prone to overfitting
    dt_model = DecisionTreeClassifier(max_depth=5, random_state=42)
    dt_acc = evaluate_model("Decision Tree (Base)", dt_model, X_train, y_train, X_test, y_test)
    results['Decision Tree'] = dt_acc
    
    # --- Ensemble Method 1: Random Forest (Bagging) ---
    # Builds 100 independent trees using bootstrapped samples and aggregates their results
    rf_model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    rf_acc = evaluate_model("Random Forest (Bagging)", rf_model, X_train, y_train, X_test, y_test)
    results['Random Forest'] = rf_acc
    
    # --- Ensemble Method 2: Gradient Boosting (Boosting) ---
    # Builds 100 trees sequentially, where each new tree corrects the errors of the combined previous trees
    gb_model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
    gb_acc = evaluate_model("Gradient Boosting (Boosting)", gb_model, X_train, y_train, X_test, y_test)
    results['Gradient Boosting'] = gb_acc

    # --- Print Results ---
    print("\n" + "=" * 60)
    print("Accuracy Results Summary")
    print("=" * 60)
    
    # Sort results for clear comparison
    sorted_results = sorted(results.items(), key=lambda item: item[1], reverse=True)
    
    for name, accuracy in sorted_results:
        print(f"{name:<25}: Accuracy = {accuracy:.4f}")
        
    print("-" * 60)
    print("Observation: Ensemble methods typically outperform a single base model by reducing variance or bias.")

if __name__ == "__main__":
    # Check for required libraries (numpy and scikit-learn)
    try:
        np.array([1, 2])
        from sklearn.ensemble import RandomForestClassifier
    except ImportError:
        print("Error: The 'numpy' and 'scikit-learn' (sklearn) libraries are required to run this simulation.")
        sys.exit(1)
            
    run_ensemble_comparison()


##This requires the scikit-learn library to run.

##This new script generates a synthetic dataset and demonstrates how both Random Forest (a bagging method) and Gradient Boosting (a boosting method) achieve higher accuracy than a simple Decision Tree by combining the strength of multiple models.

##Let me know if you would like to:

##Introduce Cross-Validation: Modify the script to use K-Fold cross-validation for more robust accuracy measurement.

##Add a Hyperparameter Search: Integrate a simple grid search or random search to show how model tuning works within an ML service.