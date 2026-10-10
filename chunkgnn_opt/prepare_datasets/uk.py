import dgl
import torch
import pandas as pd
import time
import psutil
import threading
from tqdm import tqdm

# 假设边列表文件名为 'twitter_rv.net.unDir'
edge_list_file = 'datasets/other-datasets/edge_file/uk_edge.txt.unDir'

# 获取机器的总内存量，保留整数
total_memory_gb = int(psutil.virtual_memory().total / (1024 ** 3))

# 定义一个函数，用于监控内存使用情况
def monitor_memory_usage(interval=1):
    process = psutil.Process()
    pbar = tqdm(total=total_memory_gb, desc="Memory Usage", bar_format='{l_bar}{bar}| {n:.2f}/{total_fmt} GB')
    while True:
        memory_info = process.memory_info()
        memory_usage_gb = memory_info.rss / (1024 ** 3)
        pbar.n = memory_usage_gb
        pbar.refresh()
        time.sleep(interval)

# 创建一个线程用于监控内存使用情况
monitor_thread = threading.Thread(target=monitor_memory_usage, daemon=True)
monitor_thread.start()

# 读取边列表数据
edges_data = pd.read_csv(edge_list_file, sep=' ', header=None)

# 将第一列设置为Src，第二列设置为Dst
edges_data.columns = ['Src', 'Dst']

# 从edges_data中选择src和dst列并转换为numpy数组
src = edges_data['Src'].to_numpy()
dst = edges_data['Dst'].to_numpy()

# 创建一个DGL图
g = dgl.graph((src, dst))

# 保存DGL图
output_file = 'datasets/other-datasets/datasets/uk/dgl_graph.bin'
dgl.save_graphs(output_file, [g])

print(f"Graph saved as '{output_file}'")

# 暂停1小时以观察内存使用情况
time.sleep(3600)
