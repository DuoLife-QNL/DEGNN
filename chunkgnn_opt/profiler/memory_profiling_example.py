import sys
sys.path.append("..")

import torch
import os
from profiler import MemoryProfiler

def memory_profiling_example():
    """
    示例函数，展示如何使用 MemoryProfiler
    """
    # 创建一个目录保存分析结果
    log_dir = "./memory_profiling_results"
    os.makedirs(log_dir, exist_ok=True)
    
    # 初始化内存分析器
    memory_profiler = MemoryProfiler(
        log_dir=log_dir, 
        rank=0,                   # 在分布式训练中，这会是进程的 rank
        log_interval=1,           # 每一步都记录
        enabled=True,             # 启用内存分析
        log_to_csv=True           # 将结果保存到 CSV 文件
    )
    
    # 模拟训练过程
    print("开始模拟训练过程...")
    for i in range(10):
        # 分配一些 GPU 内存 (如果有 GPU)
        if torch.cuda.is_available():
            # 每次分配一个大的张量
            size = (1000 * (i + 1), 1000)
            x = torch.randn(size, device="cuda")
        
        # 分配一些 CPU 内存
        cpu_tensor = torch.randn(10000 * (i + 1), 5000)
        
        # 记录内存使用情况
        memory_profiler.step()
        
        # 释放一些 CPU 内存
        if i % 2 == 0:
            del cpu_tensor
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    
    # 打印内存使用摘要
    memory_profiler.print_summary()
    
    # 保存内存使用摘要到文件
    memory_profiler.save_summary()
    
    print(f"内存分析完成。结果保存在 {log_dir} 目录下。")

if __name__ == "__main__":
    memory_profiling_example() 