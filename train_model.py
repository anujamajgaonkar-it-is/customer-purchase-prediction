# train_model.py

from sklearn.linear_model import LogisticRegression
import joblib

# Multiple features
# [age, income, website_visits]
X = [
    [22, 22000, 0],
    [25, 25000, 3],
    [35, 50000, 6],
    [45, 80000, 10],
    [23, 20000, 2],
    [40, 65000, 7],
    [30, 40000, 5],
]

# 1 = Buy, 0 = Not Buy
y = [0, 0, 1, 0, 1, 1, 1]

model = LogisticRegression()
model.fit(X, y)

joblib.dump(model, "customer_buy_model.pkl")

print("Model trained with multiple features & saved")
