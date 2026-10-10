import pandas as pd
import numpy as np
from scipy.sparse import coo_matrix, save_npz

# Step 1: Read the CSV file into a pandas DataFrame
# Assuming the CSV file is named 'edge_list.csv'
edge_list_file = '/home/u2023010220/Codes/ChunkGNN/datasets/other-datasets/edge_file/com-friendster.txt.unDir'
edges = pd.read_csv(edge_list_file, sep=' ', header=None, names=['source', 'target'])

if (edges['source'] < 0).any() or (edges['target'] < 0).any():
    raise ValueError("Edge list contains negative indices, which are invalid for creating an adjacency matrix.")

# Step 2: Get the number of nodes
# Assuming node IDs start from 0 and are consecutive
num_nodes = int(max(edges['source'].max(), edges['target'].max()) + 1)
print(f'num_nodes:{num_nodes}')

# Step 3: Create the adjacency matrix using scipy.sparse.coo_matrix with weight 1 for all edges
adj_matrix = coo_matrix((np.ones(len(edges)), (edges['source'], edges['target'])), shape=(num_nodes, num_nodes))

# Step 4: Save the sparse matrix as an npz file
npz_file = '/home/u2023010220/Codes/ChunkGNN/datasets/other-datasets/datasets/Friendster/adj_full.npz'
save_npz(npz_file, adj_matrix)

print(f"Sparse matrix saved to {npz_file}")
