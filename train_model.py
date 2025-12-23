import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

# Load dataset
df = pd.read_csv("/Users/shrenidhic/Downloads/sign_language_detector/sign_dataset.csv")

# Features and labels
X = df.drop("label", axis=1)
y = df["label"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train classifier
model = RandomForestClassifier()
model.fit(X_train, y_train)

print("Test Accuracy:", model.score(X_test, y_test))

# Save model
with open("/Users/shrenidhic/Downloads/sign_language_detector/sign_model.pkl", "wb") as f:
    pickle.dump(model, f)
print("Model saved as sign_model.pkl")
