import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
from math import floor, sqrt
from sklearn.tree import DecisionTreeClassifier

def TrainRF(X, Y, n_trees, min_samples_leaf):#  Train a Random Forest classifier
   
    n_samples, n_features = X.shape
    model = []
    
    # Number of features to consider at each split
    max_features = floor(sqrt(n_features))

    for _ in range(n_trees):
        # Bootstrap sampling
        indices = np.random.choice(n_samples, size=n_samples, replace=True)
        X_bootstrap = X[indices]
        Y_bootstrap = Y[indices]
        
        # Select random features
        features = np.random.choice(n_features, size=max_features, replace=False)
        X_bootstrap_subset = X_bootstrap[:, features]
        
        # Train a decision tree on the bootstrap sample and feature subset
        tree = DecisionTreeClassifier(min_samples_leaf=min_samples_leaf, max_features=None)
        tree.fit(X_bootstrap_subset, Y_bootstrap)
        
        # Store the tree and the features it was trained on
        model.append((tree, features))
    
    return model

def PredictRF(model, X): #  Predict classes using a trained Random Forest model

    
    n_samples = X.shape[0]
    predictions = np.zeros((len(model), n_samples), dtype=int)
    
    for i, (tree, features) in enumerate(model):
        # Make predictions using each tree 
        predictions[i] = tree.predict(X[:, features])
    
    # Aggregate predictions 
    final_predictions = np.apply_along_axis(lambda x: np.bincount(x).argmax(), axis=0, arr=predictions)
    
    return final_predictions


# Load dataset
data = pd.read_csv("Dataset5_XY.csv")
X = data.iloc[:, :-1].values
Y = data.iloc[:, -1].values

# Split data into training and testing sets (70% train, 30% test)
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.3, random_state=42)

# Parameters for Random Forest
n_trees = 100
min_samples_leaf_values = [1, 10]  # Compare for min_samples_leaf = 1 and 10

for min_samples_leaf in min_samples_leaf_values:
    print(f"\n--- Results for min_samples_leaf = {min_samples_leaf} ---")
    
    # Train the Custom Random Forest
    rf_model = TrainRF(X_train, Y_train, n_trees, min_samples_leaf)
    
    # Individual tree accuracies
    tree_accuracies = []
    for tree, features in rf_model:
        tree_predictions = tree.predict(X_test[:, features])
        accuracy = accuracy_score(Y_test, tree_predictions)
        tree_accuracies.append(accuracy)

    # Custom Random Forest accuracy
    rf_predictions = PredictRF(rf_model, X_test)
    rf_accuracy = accuracy_score(Y_test, rf_predictions)

    # Use the existing Random Forest Classifier for comparison
    sklearn_rf = RandomForestClassifier(
        n_estimators=n_trees,
        min_samples_leaf=min_samples_leaf,
        max_features="sqrt",  
        random_state=42,
    )
    sklearn_rf.fit(X_train, Y_train)
    sklearn_rf_predictions = sklearn_rf.predict(X_test)
    sklearn_rf_accuracy = accuracy_score(Y_test, sklearn_rf_predictions)
    
    # Plot histogram of custom tree accuracies
    plt.figure(figsize=(8, 6))
    plt.hist(tree_accuracies, bins=8, alpha=0.7, edgecolor='black', label='Tree Accuracies ')
    plt.axvline(np.mean(tree_accuracies), color='blue', linestyle='--', label='Mean Tree Accuracy')
    plt.axvline(rf_accuracy, color='red', linestyle='-', label='RF Accuracy')
    plt.axvline(sklearn_rf_accuracy, color='green', linestyle='-', label='Sklearn RF Accuracy')
    plt.title(f'Accuracy Distribution (min_samples_leaf = {min_samples_leaf})')
    plt.xlabel('Accuracy')
    plt.ylabel('Frequency')
    plt.legend()
    #plt.show()

    # Print results
    print(f"Mean Tree Accuracy : {np.mean(tree_accuracies):.4f}")
    print(f"Random Forest Accuracy: {rf_accuracy:.4f}")
    #print(f"Sklearn Random Forest Accuracy: {sklearn_rf_accuracy:.4f}")

