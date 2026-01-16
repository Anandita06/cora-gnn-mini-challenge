# Cora GNN Mini-Challenge

This is a mini Graph Neural Network (GNN) competition based on the **Cora citation network**.

## Task
Node classification on a citation graph.

Each node represents a research paper and edges represent citation links.
Given node features, predict the research topic of each paper.

## Dataset
- Nodes: ~2,700
- Features: 1,433
- Classes: 7
- Train/Test split: 70/30
- Labels for test set are hidden

## Files
- `data/train.csv`: features + labels
- `data/test.csv`: features only
- `submissions/sample_submission.csv`: example submission
- `starter_code/baseline.py`: simple baseline (Logistic Regression)
- `scoring_script.py`: organizer scoring script

## Evaluation Metric
**Macro F1-score**

This metric is chosen due to class imbalance.

## Rules
- No external data
- Any GNN model allowed
- Submissions must be CSV files

## Submission Rules

- Submissions must be made via Pull Requests
- Only CSV files in the `submissions/` folder are accepted
- One submission file per participant
- Test labels are hidden and not accessible
- Leaderboard is updated automatically

## Increased Difficulty
To make the challenge non-trivial:

- 30% of node feature dimensions are randomly masked (set to zero)
- The same feature mask is applied across all nodes
- Masking is fixed and reproducible

This encourages participants to rely on graph structure and message passing.


## Submission Format
```csv
node_id,label
0,3
1,1
2,6
...
