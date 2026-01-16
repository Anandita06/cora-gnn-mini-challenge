import pandas as pd
from sklearn.metrics import f1_score
import sys

submission_path = sys.argv[1]

submission = pd.read_csv(submission_path)
truth = pd.read_csv("data/test_labels.csv")

merged = submission.merge(truth, on="node_id")

score = f1_score(
    merged["label_y"],
    merged["label_x"],
    average="macro"
)

print(f"Submission Macro-F1: {score:.4f}")
