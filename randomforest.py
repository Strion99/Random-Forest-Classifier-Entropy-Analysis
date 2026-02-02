from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pandas as pd

# Load the dataset
data = pd.read_csv("Dataset5_XY.csv")
X = data.iloc[:, :-1].values  # Features
Y = data.iloc[:, -1].values   # Labels

# Split the dataset into training and testing sets
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.3, random_state=42)

# Train the Random Forest Classifier
n_trees = 100  # Number of trees
min_samples_leaf = 5  # Minimum samples in leaf nodes
rf_model = RandomForestClassifier(n_estimators=n_trees, min_samples_leaf=min_samples_leaf, random_state=42)
rf_model.fit(X_train, Y_train)

# Make predictions
train_predictions = rf_model.predict(X_train)
test_predictions = rf_model.predict(X_test)

# Evaluate accuracy
train_accuracy = accuracy_score(Y_train, train_predictions)
test_accuracy = accuracy_score(Y_test, test_predictions)

print("Training Accuracy:", train_accuracy)
print("Testing Accuracy:", test_accuracy)
