import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import pickle

# Load dataset (IMPORTANT: semicolon separator)
data = pd.read_csv("student-mat.csv", sep=";", encoding="latin1")

# Select required columns
data = data[["studytime", "failures", "absences", "G1", "G2", "G3"]]

X = data[["studytime", "failures", "absences", "G1", "G2"]]
y = data["G3"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Evaluate
predictions = model.predict(X_test)
r2 = r2_score(y_test, predictions)

print("Model trained successfully!")
print("R2 Score:", round(r2, 3))

# Save model
pickle.dump(model, open("model.pkl", "wb"))