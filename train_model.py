from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

HERE = Path(__file__).parent
FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]

df = pd.read_csv(HERE / "data" / "train.csv")
X = df[FEATURES]
y = df["Survived"]

# stratify: proporsi selamat di train dan test sama
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# isi data kosong pakai nilai dari data train saja
fill = {"Age": X_train["Age"].median(),
        "Embarked": X_train["Embarked"].mode()[0]}
X_train = pd.get_dummies(X_train.fillna(fill), dtype=int)
X_test = pd.get_dummies(X_test.fillna(fill), dtype=int)
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, y_pred), 3))
print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred))

(HERE / "models").mkdir(exist_ok=True)
joblib.dump(model, HERE / "models" / "titanic.joblib")
print("Model tersimpan di models/titanic.joblib")