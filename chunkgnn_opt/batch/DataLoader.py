import torch

class DataLoader:
    def __init__(self, nodes, batch_size, drop_last=False, shuffle_data=False):
        self.original_nodes = nodes.clone()  # 保存原始数据的副本
        self.nodes = nodes
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.shuffle_data = shuffle_data
        self.index = 0

    def __iter__(self):
        # 重置索引以允许重新开始迭代
        self.index = 0
        # 如果启用了 shuffle，那么在每次迭代开始时打乱数据
        if self.shuffle_data:
            shuffled_indices = torch.randperm(len(self.original_nodes))
            self.nodes = self.original_nodes[shuffled_indices]
        else:
            self.nodes = self.original_nodes
        return self

    def __next__(self):
        # 检查是否到达 tensor 的末尾
        if self.index >= len(self.nodes):
            raise StopIteration

        # 如果剩余元素少于 batch_size 并且 drop_last 为 True，则终止迭代
        if self.index + self.batch_size > len(self.nodes):
            if self.drop_last:
                raise StopIteration
            else:
                batch = self.nodes[self.index:len(self.nodes)]
                self.index = len(self.nodes)  # 更新索引以确保下一次调用会触发 StopIteration
                return batch

        # 正常取 batch_size 个元素的切片
        batch = self.nodes[self.index:self.index + self.batch_size]
        self.index += self.batch_size
        return batch
