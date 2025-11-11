import os
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, accuracy_score
from joblib import dump
import matplotlib.pyplot as plt
import seaborn as sns

# Create output directory if not exists
output_dir = "outputs"
os.makedirs(output_dir, exist_ok=True)

# Load data
iris = load_iris()
X = iris.data
y = iris.target

print(iris.feature_names, iris.target_names)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = DecisionTreeClassifier(max_depth=3, random_state=42)
model.fit(X_train, y_train)

# Save model
dump(model, os.path.join(output_dir, "model.joblib"))

# Predict
y_pred = model.predict(X_test)
print("Predictions:", y_pred[:5])
print("True labels:", y_test[:5])

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)
with open(os.path.join(output_dir, "accuracy.txt"), "w") as f:
    f.write(f"Accuracy: {accuracy}\n")

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)
np.savetxt(os.path.join(output_dir, "confusion_matrix.csv"), cm, delimiter=",", fmt='%d')

# Plot confusion matrix and save
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=iris.target_names,
            yticklabels=iris.target_names)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Decision Tree Confusion Matrix')
plt.savefig(os.path.join(output_dir, "confusion_matrix.png"))
plt.close()