import sys
sys.path.append("..")
import os

# PyTorch
import torch.multiprocessing as mp

# Logging
import logging
from logging import Logger
from torch.multiprocessing import Queue, Process, SimpleQueue
import threading

# Config
import hydra
from hydra.types import RunMode
from hydra.experimental.callback import Callback
from omegaconf import DictConfig, open_dict

# Local modules
from run import run
from helper.utils import (
    load_data,
    graph_partition,
    HostSharedMemoryPartLoader,
    HostSharedMemoryDatasetLoader
)
from helper.load_test_dataset import load_test_dataset
from loaders import GlobalGraphLoader, DeviceHandler, FeatHandler
# from multiprocessing.managers import SharedMemoryManager

class MyCallback(Callback):
    def __init__(self) -> None:
        self._pid = os.getpid()
        self._global_shm_graph_loader = None
        self._global_shm_part_loader = None
        # self._smm = SharedMemoryManager()

    def on_multirun_start(self, config: DictConfig, **kwargs) -> None:
        if config.exp_settings.read_from_shm:
            self._global_shm_graph_loader = HostSharedMemoryDatasetLoader(config, self._pid)
            self._global_shm_part_loader = HostSharedMemoryPartLoader(config, self._pid)

    
def set_logging(manager):
    # SET UP LOGGING
    # NOTE: Authough I do not know the exact reason, but it seems this command has to be put before all mp invokes to make it work
    mp.set_start_method('forkserver', force=True)
    q = manager.Queue()
    # q = SimpleQueue()
    logger = logging.getLogger(__name__)
    # logger.setLevel(logging.DEBUG)
    logger.setLevel(logging.INFO)

    def logger_thread(q):
        while True:
            record = q.get()
            if record is None:
                break
            logger.handle(record)
    
    lp = threading.Thread(target=logger_thread, args=(q,))
    lp.start()
    return lp, q

@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(conf: DictConfig):
    HYDRA_OUTPUT_DIR = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir

    device_handler = DeviceHandler(conf)
    global_graph_loader = GlobalGraphLoader(conf, device_handler) # add this line to 'on_multirun_start' to partition the graph?
    global_feat_handler = FeatHandler(device_handler, conf)
    global_graph_loader.load_graph(global_feat_handler)
    conf.model.params.batch_size = global_graph_loader.scale_batch_size(conf.model.params.batch_size)

    with mp.Manager() as manager:
        lp, q = set_logging(manager)
        try:
            mp.spawn(run, args=(device_handler, global_graph_loader, global_feat_handler, conf, HYDRA_OUTPUT_DIR, q), nprocs=device_handler.num_gpus)
        except Exception as e:
            logger = logging.getLogger(__name__)
            logger.error(e)

        q.put(None)
        lp.join()

if __name__ == "__main__":
    main()
