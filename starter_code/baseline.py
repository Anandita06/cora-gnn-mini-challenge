import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

# Load training data
train = pd.read_csv("../data/train.csv")

X = train.drop(columns=["label", "node_id"])
y = train["label"]

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_val)
score = f1_score(y_val, y_pred, average="macro")

print(f"Validation Macro-F1: {score:.4f}")

# Predict test
test = pd.read_csv("../data/test.csv")
test_X = test.drop(columns=["node_id"])

test_preds = model.predict(test_X)

submission = pd.DataFrame({
    "node_id": test["node_id"],
    "label": test_preds
})

submission.to_csv("../submissions/sample_submission.csv", index=False)
