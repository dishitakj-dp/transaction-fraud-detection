print("FILE STARTED")

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

print("Libraries imported")

df = pd.read_csv("../data/creditcard.csv")
print("Dataset loaded")

X = df.drop("Class", axis=1)
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("Data split done")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("Scaling done")

smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(
    X_train_scaled, y_train
)
print("SMOTE done")

model = LogisticRegression(max_iter=1000)
model.fit(X_train_resampled, y_train_resampled)
print("Model trained")

y_pred = model.predict(X_test_scaled)
print("Predictions done")

print(classification_report(y_test, y_pred))
print("FILE ENDED")
