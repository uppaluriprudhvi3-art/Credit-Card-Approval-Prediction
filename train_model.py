
import pandas as pd
import joblib

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load datasets
application = pd.read_csv("data/application_record.csv")
credit = pd.read_csv("data/credit_record.csv")

# Fill missing values
application["OCCUPATION_TYPE"] = application["OCCUPATION_TYPE"].fillna("Unknown")

# Create target
credit["TARGET"] = credit["STATUS"].apply(
    lambda x: 1 if x in ["1", "2", "3", "4", "5"] else 0
)

# One target per customer
credit = credit.groupby("ID")["TARGET"].max().reset_index()

# Merge
data = application.merge(credit, on="ID", how="inner")

# Encode text columns
categorical_columns = data.select_dtypes(include=["object", "string"]).columns

encoders = {}

for column in categorical_columns:
    encoder = LabelEncoder()
    data[column] = encoder.fit_transform(data[column])
    encoders[column] = encoder
    

# Features and target
X = data.drop("TARGET", axis=1)
y = data["TARGET"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Accuracy
prediction = model.predict(X_test)
accuracy = accuracy_score(y_test, prediction)

print("Accuracy:", accuracy)

# Save model
joblib.dump(
    {
        "model": model,
        "encoders": encoders
    },
    "models/credit_card_model.pkl"
)
print("Model saved successfully!")