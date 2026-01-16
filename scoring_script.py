import pandas as pd
from sklearn.metrics import f1_score
import sys
import os
import base64
from io import StringIO

submission_path = sys.argv[1]

# Load submission
submission = pd.read_csv(submission_path)

# Decode test labels from GitHub secret
labels_b64 = os.environ["TEST_LABELS_B64"]
labels_csv = base64.b64decode(labels_b64).decode("utf-8")
truth = pd.read_csv(StringIO(labels_csv))

merged = submission.merge(truth, on="node_id")

score = f1_score(
    merged["label_y"],
    merged["label_x"],
    average="macro"
)

print(f"Macro-F1: {score:.4f}")
print(score)
