import sys
import pandas as pd
from datetime import datetime

submission_file = sys.argv[1]
score = sys.argv[2]

username = submission_file.split("/")[-1].replace("_submission.csv", "")
date = datetime.utcnow().strftime("%Y-%m-%d")

# Load leaderboard
lb = pd.read_csv("leaderboard.md", sep="|", skipinitialspace=True)
lb = lb.iloc[1:]  # remove header separator
lb.columns = ["", "Rank", "Participant", "Macro-F1", "Date", ""]

new_entry = pd.DataFrame([{
    "Participant": username,
    "Macro-F1": float(score),
    "Date": date
}])

lb = pd.concat([lb, new_entry], ignore_index=True)
lb = lb.sort_values("Macro-F1", ascending=False).reset_index(drop=True)
lb["Rank"] = lb.index + 1

# Rewrite leaderboard
with open("leaderboard.md", "w") as f:
    f.write("# 🏆 Cora GNN Mini-Challenge Leaderboard\n\n")
    f.write("| Rank | Participant | Macro-F1 | Date |\n")
    f.write("|------|------------|----------|------|\n")
    for _, r in lb.iterrows():
        f.write(f"| {int(r['Rank'])} | {r['Participant']} | {r['Macro-F1']:.4f} | {r['Date']} |\n")