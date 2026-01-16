import dgl
from dgl.data import CoraGraphDataset

dataset = CoraGraphDataset()
graph = dataset[0]

print("Graph loaded")
print(graph)
print("Node features shape:", graph.ndata['feat'].shape)
print("Labels shape:", graph.ndata['label'].shape)

