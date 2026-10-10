import time
import os
import logging
import torch
from logging import Logger
from typing import Optional
from prettytable import PrettyTable
import pandas as pd

display_fields = [
    "construct subgraph: all2IB",
    "H2D: subgraph all2IB",
    "parse_arg",
    # "Forward_1: conv_all2IB",
    # "Push_1: transfer to CPU",
    # "Push_2: insert to history",
    "Push",
    # "Pull_2.1: index_select",
    # "Pull_2.2: transfer to GPU",
    "Pull",
    # "Forward_2: push_and_pull",
    # "Forward_3: conv_final_layer",
    "forward",
    "backward",
    "epoch (train)",
    "test",
    # "push_num_nodes",
    # "push_num_dim",
    # "pull_num_nodes",
    # "pull_num_dim",
    # "GPU Memory Usage",
]

try:
    # Available in Python >= 3.2
    from contextlib import ContextDecorator
except ImportError:
    import functools

class ContextDecorator(object):  # type: ignore[no-redef]

        def __enter__(self):
            raise NotImplementedError

        def __exit__(self, exc_type, exc_val, exc_tb):
            raise NotImplementedError

        def __call__(self, func):
            @functools.wraps(func)
            def wrapped(*args, **kwargs):
                with self:
                    return func(*args, **kwargs)

            return wrapped

class Metric(ContextDecorator):
    def __init__(self, name: Optional[str] = None, logger: Optional[Logger] = None):
        self.times = {}
        self.counts = {}
        self.starts = {}
        self.sets = {}
        self.record_durations = {}
        self._name = name
        self._cuda_sync = False
        self.disabled = False
        if name is None:
            self._name = "pid_{}_time_{}".format(os.getpid(), time.strftime("%Y%m%d%H%M%S", time.localtime()))
        self._logger = logger
        self._timer_stack = []

    def __enter__(self):
        self.start(self._timer_stack[-1], record_durations=self.record_durations[self._timer_stack[-1]])

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop(self._timer_stack[-1])
        self._timer_stack.pop()

    def record(self, name, record_duration=False):
        self._timer_stack.append(name)
        self.record_durations[name] = record_duration
        return self

    def disable_metric(self):
        self.disabled = True
    
    def enable_metric(self):
        self.disabled = False

    def set_cuda_sync(self):
        self._cuda_sync = True

    def unset_cuda_sync(self):
        self._cuda_sync = False

    def start(self, name, cuda_sync=None, record_durations=False):
        if self.disabled:
            return
        if cuda_sync == None:
            if self._cuda_sync:
                torch.cuda.synchronize()
        else:
            if cuda_sync:
                torch.cuda.synchronize()
        self.record_durations[name] = record_durations
        self.starts[name] = time.time()

    def stop(self, name, cuda_sync=False):
        if self.disabled:
            return
        if cuda_sync:
            torch.cuda.synchronize()
        if name not in self.times:
            self.times[name] = []
            self.counts[name] = 0
        self.times[name].append(time.time() - self.starts[name])
        self.counts[name] += 1

    def set(self, name, value, record_duration=False):
        if self.disabled:
            return
        if name not in self.sets:
            self.sets[name] = []
            self.counts[name] = 0
            self.record_durations[name] = record_duration
        self.sets[name].append(value)
        self.counts[name] += 1
         
    def _get_count(self, name):
        if name in self.counts:
            return self.counts[name]
        else:
            return 0
    
    def _average(self, name):
        if name in self.times and self.counts[name] > 0:
            return sum(self.times[name]) / self.counts[name]
        else:
            return 0

    def _max_time(self, name):
        if name in self.times and self.counts[name] > 0:
            return max(self.times[name])
        else:
            return 0

    def _min_time(self, name):
        if name in self.times and self.counts[name] > 0:
            return min(self.times[name])
        else:
            return 0

    def print_metrics(self, output_file=None, output_csv: Optional[str] = None, output_duration_file: Optional[str] = None):
        # assert(self._logger)
        # self._log_metrics(output_csv=output_csv, output_duration_file=output_duration_file)
        
        # if output_file:
        #     with open(output_file, 'w') as f:
        #         self._print_metrics(f)
        
        if self._logger:
            self._log_metrics(output_csv=output_csv, output_duration_file=output_duration_file)
        else:
            self._print_metrics()
    
    def logger_print_metrics(self):
        self._log_metrics()

    def print_metrics_cmdline(self):
        self._print_metrics()
        
    def _print_metrics(self, output_file=None):
        table = PrettyTable()
        transposed_table = PrettyTable()
        table.field_names = ["Name", "Count", "Average", "Max", "Min", "Category"]
        transposed_table.add_column("Metric", ["Count", "Average", "Max", "Min", "Category"])
        table.float_format = ".4"
        transposed_table.float_format = ".4"
        table.align["Name"] = "l"
        for name in self.times.keys():
            count = self._get_count(name)
            avg = self._average(name)
            max_time = self._max_time(name)
            min_time = self._min_time(name)
            table.add_row([name, count, avg, max_time, min_time, "Time"])
            transposed_table.add_column(name, [count, avg, max_time, min_time, "Time"])
        for name in self.sets.keys():
            count = self._get_count(name)
            avg = sum(self.sets[name]) / count
            max_value = max(self.sets[name])
            min_value = min(self.sets[name])
            table.add_row([name, count, avg, max_value, min_value, "Value"])
            transposed_table.add_column(name, [count, avg, max_value, min_value, "Value"])
        table.title = "Metrics for {}".format(self._name)
        transposed_table.title = "Metrics for {}".format(self._name)

        if output_file:
            with open(output_file, 'w') as f:
                f.write(str(table))
        else:
            print(table)
            print(transposed_table)

    def _log_metrics(self, log: Optional[Logger] = None, output_csv: Optional[str] = None, output_duration_file: Optional[str] = None):
        if log is None:
            log = self._logger
        header = ["Name", "Count", "Average", "Max", "Min", "Category"]
        table = PrettyTable(header)
        transposed_table = PrettyTable()
        transposed_table.add_column("Metric", ["Count", "Average", "Max", "Min", "Category"])
        table.align["Name"] = "l"
        for name in self.times.keys():
            count = self._get_count(name)
            avg = self._average(name)
            max_time = self._max_time(name)
            min_time = self._min_time(name)
            table.add_row([name, count, f"{avg:.8f}", f"{max_time:.8f}", f"{min_time:.8f}", "Time"])
            transposed_table.add_column(name, [count, f"{avg:.8f}", f"{max_time:.8f}", f"{min_time:.8f}", "Time"])
        for name in self.sets.keys():
            count = self._get_count(name)
            avg = sum(self.sets[name]) / count
            max_value = max(self.sets[name])
            min_value = min(self.sets[name])
            table.add_row([name, count, avg, max_value, min_value, "Value"])
            transposed_table.add_column(name, [count, avg, max_value, min_value, "Value"])
        
        table.title = "Metrics for {}".format(self._name)
        transposed_table.title = "Metrics for {}".format(self._name)

        log.info("\n" + table.get_formatted_string('text'))
        

        # print(transposed_table.get_formatted_string('json', fields=display_fields))

        if output_csv:
            with open(output_csv, 'w') as f:
                f.write(transposed_table.get_formatted_string('csv'))


        if output_duration_file:
            duration_data = {}
            for name in self.record_durations.keys():
                if self.record_durations[name]:
                    if name in self.times:
                        duration_data[name] = self.times[name]
                    elif name in self.sets:
                        duration_data[name] = self.sets[name]

            # 创建一个字典，其中每个键是列名，值是列数据（可以长度不一）
            duration_dict = {name: pd.Series(data) for name, data in duration_data.items()}
            if not duration_dict:
                return

            # 使用 pd.concat 来创建 DataFrame，忽略缺失值
            duration_df = pd.concat(duration_dict, axis=1)

            duration_df = pd.DataFrame(duration_data)
            duration_df.to_csv(output_duration_file)