import dgl
import pandas as pd
import numpy as np
from dgl.data import CoraGraphDataset

MASK_RATIO = 0.30
RANDOM_SEED = 42

dataset = CoraGraphDataset()
g = dataset[0]

#features = g.ndata['feat'].numpy()

features = g.ndata['feat'].numpy()

np.random.seed(RANDOM_SEED)

num_features = features.shape[1]
num_mask = int(MASK_RATIO * num_features)

masked_feature_indices = np.random.choice(
    num_features, num_mask, replace=False
)

# Mask features (set to zero)
features[:, masked_feature_indices] = 0

print(f"Masked {num_mask}/{num_features} features ({MASK_RATIO*100:.0f}%)")

labels = g.ndata['label'].numpy()
node_ids = np.arange(g.num_nodes())

# Create dataframe
df = pd.DataFrame(features)
df['node_id'] = node_ids
df['label'] = labels

# Shuffle
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Train / Test split (70 / 30)
train_size = int(0.7 * len(df))
train_df = df.iloc[:train_size]
test_df = df.iloc[train_size:]

# Save
train_df.to_csv("data/train.csv", index=False)
test_df.drop(columns=["label"]).to_csv("data/test.csv", index=False)

# Save hidden test labels (ONLY FOR YOU)
test_df[['node_id', 'label']].to_csv("data/test_labels.csv", index=False)

print("Saved train.csv, test.csv, test_labels.csv")
