import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# Step 1: Load Data
df = pd.read_csv("housing.csv")

# Step 2: Exploratory Data Analysis (EDA)
print("--- Dataset Shape ---")
print(df.shape)

print("\n--- First 5 Rows ---")
print(df.head())

print("\n--- Dataset Info ---")
print(df.info())

print("\n--- Summary Statistics ---")
print(df.describe())

print("\n--- Missing Values Count (Before Imputation) ---")
print(df.isnull().sum())

# Step 3: Handle Missing Values
# Fill missing bedrooms with the median (numeric)
df["bedrooms"] = df["bedrooms"].fillna(df["bedrooms"].median())

# Fill missing neighborhood with the mode (categorical)
df["neighborhood"] = df["neighborhood"].fillna(df["neighborhood"].mode()[0])

print("\n--- Missing Values Count (After Imputation) ---")
print(df.isnull().sum())  # Confirm zero missing now

# Step 4: One-Hot Encoding & Train/Test Split
df_encoded = pd.get_dummies(df, columns=["neighborhood"], drop_first=True)

X = df_encoded.drop(columns=["price"])
y = df_encoded["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 5: Model Training
model = LinearRegression()
model.fit(X_train, y_train)

# Step 6: Model Evaluation
y_pred = model.predict(X_test)

print("\n--- Model Evaluation ---")
print("MAE:", mean_absolute_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R2 Score:", r2_score(y_test, y_pred))

# Step 7: Scatter Plot (Actual vs. Predicted)
plt.figure(figsize=(6, 6))
plt.scatter(y_test, y_pred, alpha=0.6, color="#2563eb")

# Add a 45-degree reference line for ideal predictions
lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
plt.plot(lims, lims, color="gray", linestyle="--", linewidth=1)

plt.xlabel("Actual price")
plt.ylabel("Predicted price")
plt.title("Actual vs Predicted House Price")
plt.tight_layout()
plt.savefig("housing_actual_vs_predicted.png", dpi=150)
plt.show()