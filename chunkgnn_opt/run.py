import sys
sys.path.append(".")

import faulthandler
import signal
faulthandler.enable()

# 捕捉 SIGUSR1 信号以打印堆栈跟踪
signal.signal(signal.SIGUSR1, lambda signum, frame: faulthandler.dump_traceback())

import logging
import os

from omegaconf import DictConfig
from multiprocessing import Queue

import torch
from communicator import ChunkGNNCommunicator
from loaders import DeviceHandler, GlobalGraphLoader, LocalGraphLoader, FeatHandler
from models import ModelHandler

from train import Trainer, Evaluator
from train.DistGASTrainer import Trainer as DistGASTrainer

from helper import Metric
from profiler import Profiler

def get_log_metric(conf: DictConfig, device_handler: DeviceHandler, q: Queue):
    if device_handler.num_gpus > 1:
        qh = logging.handlers.QueueHandler(q)
        root = logging.getLogger()
        root.setLevel(logging.DEBUG)
        root.addHandler(qh)
    log = logging.getLogger("Process-{}".format(device_handler.rank))
    if conf.log.level == 'debug':
        log.setLevel(logging.DEBUG)
    elif conf.log.level == 'info':
        log.setLevel(logging.INFO)
    metric = Metric(logger=log)
    if conf.run_env.prof.cuda_sync:
        metric.set_cuda_sync()

    return log, metric

def run(rank, global_device_handler: DeviceHandler, global_graph_loader: GlobalGraphLoader, global_feat_handler: FeatHandler, conf: DictConfig, HYDRA_OUTPUT_DIR: str, q: Queue):
    torch.manual_seed(5828)
    local_device_handler = global_device_handler.set_rank(rank)
    communicator = ChunkGNNCommunicator(conf, local_device_handler)
    profiler = Profiler(conf, HYDRA_OUTPUT_DIR)

    log, metric = get_log_metric(conf, local_device_handler, q)
    
    local_graph_loader = LocalGraphLoader(conf, local_device_handler, global_graph_loader.out_channels)
    local_feat_handler = FeatHandler(local_device_handler, conf)
    local_graph_loader.load_graph(local_feat_handler)

    model_handler = ModelHandler(conf, local_device_handler)
    local_feat_handler.init_hist(model_handler.hidden_channels, model_handler.num_layers)

    if conf.training_settings.system_name == 'chunkgnn':
        trainer = Trainer(conf, local_device_handler, local_graph_loader, local_feat_handler, model_handler, communicator, metric, profiler)
    elif conf.training_settings.system_name == 'distgas':
        trainer = DistGASTrainer(conf, local_device_handler, local_graph_loader, local_feat_handler, model_handler, communicator, metric, profiler)
    else:
        raise ValueError("Unsupported system: system name should be one of 'chunkgnn' or 'distgas'")

    standalone_inf = conf.training_settings.standalone_inf
    if standalone_inf:
        evaluator = Evaluator(conf, global_device_handler, global_graph_loader, model_handler, global_feat_handler, log)
    else:
        evaluator = Evaluator(conf, local_device_handler, local_graph_loader, model_handler, global_feat_handler, log)

    trainer.set_evaluator(evaluator)

    num_epochs = trainer._num_epochs
    evaluate: bool = conf.training_settings.evaluate and local_device_handler.rank == 0

    profiler.start()
    for epoch in range(num_epochs):

        if epoch == 0:
            metric.disable_metric()
        else:
            metric.enable_metric()
            
        evaluate_epoch = evaluate and (epoch + 1) % conf.training_settings.test_every == 0
        
        with metric.record("Epoch", record_duration=conf.exp_settings.epoch.record_time):
            logits, nids, loss = trainer.train(record_logits=((not standalone_inf) and evaluate_epoch))
        log.info(f"Epoch: {epoch}, Loss: {loss}")
        best_test = 0
        if evaluate_epoch:
            if not standalone_inf:
                for logit, nid in zip(logits, nids):
                    evaluator.store(logit, nid)
            res = evaluator.evaluate_and_show(epoch, with_trained_logits=not standalone_inf)
            best_test = res[-1]
        metric.set("Accuracy_Epoch", best_test, conf.exp_settings.epoch.record_acc)

        communicator.barrier()
    
    if local_device_handler.rank == 0 and conf.training_settings.save_model:
        model_handler.save_model(HYDRA_OUTPUT_DIR)

    profiler.stop()
    DURATION_FILE_PATH = os.path.join(HYDRA_OUTPUT_DIR, 'duration.csv') if communicator.rank == 0 else None
    metric.print_metrics(output_duration_file=DURATION_FILE_PATH)
    
    log.info(f"Rank {local_device_handler.rank} Exited.")

    exit(0)