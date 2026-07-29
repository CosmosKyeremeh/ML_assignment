import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay

# Step 1: Load Data
df = pd.read_csv("customers.csv")

# Step 2: Exploratory Data Analysis (EDA)
print("--- Dataset Shape ---")
print(df.shape)

print("\n--- First 5 Rows ---")
print(df.head())

print("\n--- Dataset Info ---")
print(df.info())

print("\n--- Summary Statistics ---")
print(df.describe())

print("\n--- Missing Values Count ---")
print(df.isnull().sum())

# Step 3: Handle Missing Values
df["income"] = df["income"].fillna(df["income"].median())
df["contract_type"] = df["contract_type"].fillna(df["contract_type"].mode()[0])

# Step 4: Encode Categorical Variables & Train/Test Split
df_encoded = pd.get_dummies(df, columns=["contract_type", "payment_method"], drop_first=True)

X = df_encoded.drop(columns=["churn"])
y = df_encoded["churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Step 5: Model Training
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Step 6: Model Evaluation
y_pred = model.predict(X_test)

print("\n--- Model Evaluation ---")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Step 7: Visualization
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=["No churn", "Churn"], cmap="Blues"
)
plt.title("Confusion Matrix — Customer Churn")
plt.tight_layout()
plt.savefig("customers_confusion_matrix.png", dpi=150)
plt.show()