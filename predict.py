import joblib
import numpy as np

# Load trained model
model = joblib.load("iris_classifier.pkl")

# Example input: [sepal length, sepal width, petal length, petal width]
sample = np.array([[5.1, 3.5, 1.4, 0.2]])

# Predict class
prediction = model.predict(sample)

# Class labels
class_names = ["Setosa", "Versicolor", "Virginica"]

print("Predicted Iris Species:", class_names[prediction[0]])
