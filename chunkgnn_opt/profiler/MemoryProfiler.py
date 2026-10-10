import sys
sys.path.append("..")

import os
import time
import torch
import numpy as np
import psutil
import csv
from typing import Dict, List, Optional
from datetime import datetime
from loaders.FeatHandler import FeatHandler
class MemoryProfiler:
    """
    A profiler for tracking memory usage during training.
    Captures both CUDA GPU memory and CPU memory.
    """
    def __init__(self, log_dir: str, rank: int = 0, log_interval: int = 10, 
                 enabled: bool = True, log_to_csv: bool = True, metric=None, feat_handler=None):
        """
        Initialize the memory profiler.
        
        Args:
            log_dir: Directory to save the memory logs
            rank: Process rank for distributed training
            log_interval: How often to log memory usage (in steps)
            enabled: Whether memory profiling is enabled
            log_to_csv: Whether to save memory logs to CSV
            metric: Metric object to record memory stats
            feat_handler: FeatHandler object to record embedding memory usage
        """
        self.rank = rank
        self.log_interval = log_interval
        self.enabled = enabled
        self.log_to_csv = log_to_csv
        self.step_counter = 0
        self.metric = metric
        self.feat_handler = feat_handler
        
        # Set up logging directories
        self.log_dir = os.path.join(log_dir, 'memory_profile')
        if self.enabled and rank == 0 and not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir, exist_ok=True)
        
        # Memory usage records
        self.records = {
            'step': [],
            'timestamp': [],
            'cpu_percent': [],
            'cpu_memory_used_gb': [],
            'cuda_memory_allocated_gb': [],
            'cuda_memory_reserved_gb': [],
            'cuda_max_memory_allocated_gb': [],
            'cuda_max_memory_reserved_gb': [],
            'embedding_memory_gb': [],
            'total_features_memory_gb': [],
        }
        
        # For tracking peak memory usage
        self.peak_cpu_memory = 0
        self.peak_gpu_memory_allocated = 0
        self.peak_gpu_memory_reserved = 0
        self.peak_history_memory = 0
        
        # CSV file path
        self.csv_path = os.path.join(self.log_dir, f'memory_profile_rank{rank}.csv')
    
    def get_cpu_memory_usage(self) -> Dict[str, float]:
        """Get current CPU memory usage."""
        process = psutil.Process(os.getpid())
        cpu_percent = process.cpu_percent()
        memory_info = process.memory_info()
        memory_used_gb = memory_info.rss / (1024 ** 3)  # Convert to GB
        
        return {
            'cpu_percent': cpu_percent,
            'cpu_memory_used_gb': memory_used_gb
        }
    
    def get_gpu_memory_usage(self) -> Dict[str, float]:
        """Get current GPU memory usage if CUDA is available."""
        if not torch.cuda.is_available():
            return {
                'cuda_memory_allocated_gb': 0,
                'cuda_memory_reserved_gb': 0,
                'cuda_max_memory_allocated_gb': 0,
                'cuda_max_memory_reserved_gb': 0
            }
        
        # Current memory usage
        allocated = torch.cuda.memory_allocated() / (1024 ** 3)  # GB
        reserved = torch.cuda.memory_reserved() / (1024 ** 3)    # GB
        
        # Max memory stats
        max_allocated = torch.cuda.max_memory_allocated() / (1024 ** 3)  # GB
        max_reserved = torch.cuda.max_memory_reserved() / (1024 ** 3)    # GB
        
        return {
            'cuda_memory_allocated_gb': allocated,
            'cuda_memory_reserved_gb': reserved,
            'cuda_max_memory_allocated_gb': max_allocated,
            'cuda_max_memory_reserved_gb': max_reserved
        }
    
    def get_embedding_memory_usage(self) -> Dict[str, float]:
        """Get current embedding memory usage if FeatHandler is available."""
        if self.feat_handler is None or not hasattr(self.feat_handler, 'get_memory_usage'):
            return {
                'total_hist_memory_gb': 0,
                'total_memory_gb': 0
            }
        
        memory_info = self.feat_handler.get_memory_usage()
        
        return {
            'total_hist_memory_gb': memory_info.get('total_hist_memory_gb', 0),
            'total_memory_gb': memory_info.get('total_memory_gb', 0)
        }
    
    def step(self):
        """Record memory usage at current step."""
        if not self.enabled:
            return
        
        self.step_counter += 1
        
        # Only log every log_interval steps
        if self.step_counter % self.log_interval != 0:
            return
        
        # Get memory usage
        cpu_stats = self.get_cpu_memory_usage()
        gpu_stats = self.get_gpu_memory_usage()
        embedding_stats = self.get_embedding_memory_usage()
        
        # Update peak memory
        self.peak_cpu_memory = max(self.peak_cpu_memory, cpu_stats['cpu_memory_used_gb'])
        if torch.cuda.is_available():
            self.peak_gpu_memory_allocated = max(
                self.peak_gpu_memory_allocated, 
                gpu_stats['cuda_memory_allocated_gb']
            )
            self.peak_gpu_memory_reserved = max(
                self.peak_gpu_memory_reserved, 
                gpu_stats['cuda_memory_reserved_gb']
            )
        self.peak_history_memory = max(
            self.peak_history_memory,
            embedding_stats['total_hist_memory_gb']
        )
        
        # Record data
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.records['step'].append(self.step_counter)
        self.records['timestamp'].append(timestamp)
        self.records['cpu_percent'].append(cpu_stats['cpu_percent'])
        self.records['cpu_memory_used_gb'].append(cpu_stats['cpu_memory_used_gb'])
        self.records['cuda_memory_allocated_gb'].append(gpu_stats['cuda_memory_allocated_gb'])
        self.records['cuda_memory_reserved_gb'].append(gpu_stats['cuda_memory_reserved_gb'])
        self.records['cuda_max_memory_allocated_gb'].append(gpu_stats['cuda_max_memory_allocated_gb'])
        self.records['cuda_max_memory_reserved_gb'].append(gpu_stats['cuda_max_memory_reserved_gb'])
        self.records['embedding_memory_gb'].append(embedding_stats['total_hist_memory_gb'])
        self.records['total_features_memory_gb'].append(embedding_stats['total_memory_gb'])
        
        # Log to console
        if self.rank == 0:
            print(f"[MemoryProfiler] Step {self.step_counter}:")
            print(f"  CPU Memory: {cpu_stats['cpu_memory_used_gb']:.2f} GB")
            if torch.cuda.is_available():
                print(f"  GPU Memory Allocated: {gpu_stats['cuda_memory_allocated_gb']:.2f} GB")
                print(f"  GPU Memory Reserved: {gpu_stats['cuda_memory_reserved_gb']:.2f} GB")
            print(f"  History Embeddings Memory: {embedding_stats['total_hist_memory_gb']:.2f} GB")
            print(f"  Total Features Memory: {embedding_stats['total_memory_gb']:.2f} GB")
                
        # Record to metric if provided
        if self.metric is not None:
            self.metric.set('CPU_Memory_GB', cpu_stats['cpu_memory_used_gb'])
            if torch.cuda.is_available():
                self.metric.set('GPU_Memory_GB', gpu_stats['cuda_max_memory_allocated_gb'])
            # Record embedding memory usage
            self.metric.set('Total_Hist_Memory_GB', embedding_stats['total_hist_memory_gb'])
            self.metric.set('Total_Feat_Memory_GB', embedding_stats['total_memory_gb'])
        
        # Save to CSV if needed
        if self.log_to_csv and self.rank == 0:
            self._save_to_csv()
    
    def _save_to_csv(self):
        """Save memory records to CSV file."""
        # Check if file exists to write headers
        file_exists = os.path.isfile(self.csv_path)
        
        with open(self.csv_path, 'a', newline='') as csvfile:
            fieldnames = list(self.records.keys())
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            if not file_exists:
                writer.writeheader()
            
            # Write the last record
            row = {k: v[-1] for k, v in self.records.items()}
            writer.writerow(row)
    
    def get_summary(self) -> Dict[str, float]:
        """Get summary of memory usage statistics."""
        if not self.enabled or len(self.records['step']) == 0:
            return {}
        
        summary = {
            'peak_cpu_memory_gb': self.peak_cpu_memory,
            'peak_gpu_memory_allocated_gb': self.peak_gpu_memory_allocated,
            'peak_gpu_memory_reserved_gb': self.peak_gpu_memory_reserved,
            'avg_cpu_memory_gb': np.mean(self.records['cpu_memory_used_gb']),
            'avg_gpu_memory_allocated_gb': np.mean(self.records['cuda_memory_allocated_gb']),
            'avg_gpu_memory_reserved_gb': np.mean(self.records['cuda_memory_reserved_gb']),
            'peak_embedding_memory_gb': self.peak_history_memory,
            'avg_embedding_memory_gb': np.mean(self.records['embedding_memory_gb']),
            'avg_total_features_memory_gb': np.mean(self.records['total_features_memory_gb'])
        }
        
        return summary
    
    def reset_max_stats(self):
        """Reset maximum memory statistics."""
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self.peak_cpu_memory = 0
        self.peak_gpu_memory_allocated = 0
        self.peak_gpu_memory_reserved = 0
        self.peak_history_memory = 0
    
    def print_summary(self):
        """Print memory usage summary."""
        if not self.enabled:
            return
        
        summary = self.get_summary()
        if not summary:
            return
        
        print("\n=== Memory Usage Summary ===")
        print(f"Peak CPU Memory: {summary['peak_cpu_memory_gb']:.2f} GB")
        print(f"Average CPU Memory: {summary['avg_cpu_memory_gb']:.2f} GB")
        
        if torch.cuda.is_available():
            print(f"Peak GPU Memory Allocated: {summary['peak_gpu_memory_allocated_gb']:.2f} GB")
            print(f"Peak GPU Memory Reserved: {summary['peak_gpu_memory_reserved_gb']:.2f} GB")
            print(f"Average GPU Memory Allocated: {summary['avg_gpu_memory_allocated_gb']:.2f} GB")
            print(f"Average GPU Memory Reserved: {summary['avg_gpu_memory_reserved_gb']:.2f} GB")
            
        print(f"Peak History Embeddings Memory: {summary['peak_embedding_memory_gb']:.2f} GB")
        print(f"Average History Embeddings Memory: {summary['avg_embedding_memory_gb']:.2f} GB")
        print(f"Average Total Features Memory: {summary['avg_total_features_memory_gb']:.2f} GB")
        print("============================\n")
        
    def save_summary(self):
        """Save memory usage summary to file."""
        if not self.enabled or self.rank != 0:
            return
        
        summary = self.get_summary()
        if not summary:
            return
        
        summary_path = os.path.join(self.log_dir, 'memory_summary.txt')
        with open(summary_path, 'w') as f:
            f.write("=== Memory Usage Summary ===\n")
            f.write(f"Peak CPU Memory: {summary['peak_cpu_memory_gb']:.2f} GB\n")
            f.write(f"Average CPU Memory: {summary['avg_cpu_memory_gb']:.2f} GB\n")
            
            if torch.cuda.is_available():
                f.write(f"Peak GPU Memory Allocated: {summary['peak_gpu_memory_allocated_gb']:.2f} GB\n")
                f.write(f"Peak GPU Memory Reserved: {summary['peak_gpu_memory_reserved_gb']:.2f} GB\n")
                f.write(f"Average GPU Memory Allocated: {summary['avg_gpu_memory_allocated_gb']:.2f} GB\n")
                f.write(f"Average GPU Memory Reserved: {summary['avg_gpu_memory_reserved_gb']:.2f} GB\n")
                
            f.write(f"Peak History Embeddings Memory: {summary['peak_embedding_memory_gb']:.2f} GB\n")
            f.write(f"Average History Embeddings Memory: {summary['avg_embedding_memory_gb']:.2f} GB\n")
            f.write(f"Average Total Features Memory: {summary['avg_total_features_memory_gb']:.2f} GB\n")
            f.write("============================\n") 