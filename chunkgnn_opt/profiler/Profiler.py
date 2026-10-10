import sys
sys.path.append("..")

import os

import torch
from torch.utils.tensorboard import SummaryWriter

class GlobalIterater(object):
    def __init__(self):
        self.iter = 0

    def __call__(self):
        self.iter += 1
        return self.iter - 1

class Profiler(object):
    ACCLOG: bool
    PROFILING: bool

    iter: GlobalIterater
    writer: SummaryWriter
    prof: torch.profiler.profile
    prof_path: str

    def __init__(self, conf, hydra_output_dir: str):
        profiling_settings = conf.run_env.prof
        self.PROFILING = profiling_settings.profiling
        self.ACCLOG = profiling_settings.acclog
        self.prof_path = os.path.join(hydra_output_dir, 'profiler/')

        if self.ACCLOG:
            self.writer = SummaryWriter(self.prof_path)
            self.iter = GlobalIterater()

        if self.PROFILING:
            self.prof = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                schedule=torch.profiler.schedule(
                    skip_first=300,
                    wait=100, 
                    warmup=100,
                    active=10, 
                    repeat=1
                ),
                on_trace_ready=torch.profiler.tensorboard_trace_handler(self.prof_path),
                with_stack=True,
                with_modules=True,
                profile_memory=True, 
                record_shapes=True
            )
    
    def step(self):
        if self.PROFILING:
            self.prof.step()

    def start(self):
        if self.PROFILING:
            self.prof.start()
    
    def stop(self):
        if self.PROFILING:
            self.prof.stop()