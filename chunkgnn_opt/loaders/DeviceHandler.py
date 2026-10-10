from typing import List
import torch
from omegaconf import DictConfig

class DeviceHandler(object):
    _rank: int
    _devices: List
    _world_size: int
    _device: torch.device
    _inference_device: torch.device
    _inference_buffer_device: torch.device

    def __init__(self, conf: DictConfig):
        self._devices = conf.run_env.device_settings.devices
        self._world_size = len(self._devices)
        self._inference_device = torch.device(conf.run_env.device_settings.inference.device)
        self._inference_buffer_device = torch.device(conf.run_env.device_settings.inference.buffer)

    def set_rank(self, rank: int):
        self._rank = rank
        dev_id = self._devices[self._rank]
        torch.cuda.set_device(dev_id)
        self._device = f'cuda:{dev_id}'
        return self

    @property
    def num_gpus(self):
        return self._world_size

    @property
    def rank(self):
        return self._rank
    
    @property
    def device(self):
        return self._device
    
    @property
    def inference_device(self):
        return self._inference_device

    @property
    def inference_buffer_device(self):
        return self._inference_buffer_device