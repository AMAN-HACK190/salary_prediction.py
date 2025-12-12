import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib


np.random.seed(42)
n = 120

experience = np.random.randint(0, 15, n)
test_score = np.random.randint(50, 100, n)
education = np.random.choice(["High School", "Bachelor", "Master"], n)

# Salary based on rules + noise
salary = (
    30000 +
    experience * 3000 +
    test_score * 150 +
    np.where(education=="Bachelor", 8000, 0) +
    np.where(education=="Master", 15000, 0) +
    np.random.randint(-5000, 5000, n)
)

df = pd.DataFrame({
    "experience": experience,
    "test_score": test_score,
    "education": education,
    "salary": salary
})

print(df.head())

# 2) Train/Test Split

X = df.drop("salary", axis=1)
y = df["salary"]

categorical_features = ["education"]
numeric_features = ["experience", "test_score"]

# OneHotEncode categorical columns
preprocess = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(drop="first"), categorical_features),
        ("num", "passthrough", numeric_features)
    ]
)

# 3) SIMPLE Linear Regression (salary ~ experience)

X_simple = df[["experience"]]
X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(X_simple, y, test_size=0.2, random_state=42)

simple_model = LinearRegression()
simple_model.fit(X_train_s, y_train_s)

y_pred_s = simple_model.predict(X_test_s)

rmse_s = np.sqrt(mean_squared_error(y_test_s, y_pred_s))
r2_s = r2_score(y_test_s, y_pred_s)


X_train_m, X_test_m, y_train_m, y_test_m = train_test_split(X, y, test_size=0.2, random_state=42)

multiple_model = Pipeline(steps=[
    ("preprocess", preprocess),
    ("regressor", LinearRegression())
])

multiple_model.fit(X_train_m, y_train_m)

y_pred_m = multiple_model.predict(X_test_m)

rmse_m = np.sqrt(mean_squared_error(y_test_m, y_pred_m))
r2_m = r2_score(y_test_m, y_pred_m)

print("\n--- Model Comparison ---")
print(f"Simple Regression RMSE: {rmse_s:.2f}, R²: {r2_s:.3f}")
print(f"Multiple Regression RMSE: {rmse_m:.2f}, R²: {r2_m:.3f}")


best_model = multiple_model if r2_m > r2_s else simple_model

joblib.dump(best_model, "best_salary_model.pkl")
print("\nBest model saved as best_salary_model.pkl")
