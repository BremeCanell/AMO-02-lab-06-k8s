import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

df = pd.read_csv("titanic.csv")

features = ["Pclass", "Sex", "Age", "SibSp", "Parch"]
target = "Fare"

X = df[features].copy()
y = df[target]

X["Age"] = X["Age"].fillna(X["Age"].median())
X = pd.get_dummies(X, columns=["Sex"])

columns_order = list(X.columns)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)

joblib.dump({"model": model, "columns": columns_order}, "stages/01-lorem/app/model.pkl")

print(f"Модель обучена! Использованные колонки: {columns_order}")
print("Файл model.pkl успешно создан.")