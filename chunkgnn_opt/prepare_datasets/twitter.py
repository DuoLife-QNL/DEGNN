import dgl
import torch
from tqdm import tqdm

# 假设边列表文件名为 'twitter_rv.net.unDir'
edge_list_file = 'datasets/other-datasets/edge_file/twitter_rv.net.unDir'

# 读取边列表文件并添加进度条
edges = []
with open(edge_list_file, 'r') as f:
    for line in tqdm(f, desc="Reading edges"):
        src, dst = map(int, line.strip().split())
        edges.append((src, dst))

# 提取源节点和目标节点列表
src_nodes, dst_nodes = zip(*edges)

# 构建DGL图
graph = dgl.graph((torch.tensor(src_nodes), torch.tensor(dst_nodes)))

# 将图保存为DGL二进制格式
output_file = 'datasets/other-datasets/datasets/twitter/dgl_graph.bin'
dgl.save_graphs(output_file, [graph])

print(f"Graph saved as '{output_file}'")
