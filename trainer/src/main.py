import multiprocessing
from contextlib import contextmanager
from threading import Thread

import torch

import config as cfg
import inference
from engine import start_engine
from evaluation import background_evaluation
from network import PolicyValueNet
from train import train
from train_sample import SampleSource


def run(options: cfg.RunConfig):
    options.apply()
    cfg.TRAINING_PHASE = "supervised" if options.supervised else "reinforcement"
    config = options.selfplay()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    context = multiprocessing.get_context("spawn")
    stopping = context.Event()
    # 累计推理批次数、局面数，供训练进程计算区间平均批大小。
    inference_totals = context.Array("q", 2)

    @contextmanager
    def live_source():
        cfg.TRAINING_PHASE = "reinforcement"
        with start_engine(config) as (runtime, engine):
            assert isinstance(runtime, cfg.SelfplayConfig)
            worker = context.Process(
                target=inference.run,
                args=(runtime.inference, device, dtype, options, stopping, inference_totals),
            )
            worker.start()

            def monitor_inference():
                # 推理进程在连接前退出时，也要让等待训练样本的线程解除阻塞。
                worker.join()
                if worker.exitcode and engine.poll() is None:
                    engine.terminate()

            monitor = Thread(target=monitor_inference)
            monitor.start()
            try:
                yield runtime.train_sample_socket
                if worker.exitcode or engine.poll() not in (None, 0):
                    raise RuntimeError("自对弈进程异常退出")
            finally:
                stopping.set()
                engine.terminate()
                monitor.join(timeout=5)
                if monitor.is_alive():
                    worker.kill()
                    monitor.join()

    source = SampleSource(live_source, options.supervised)
    with background_evaluation(options, device, dtype) as submit:
        train(PolicyValueNet(), device, dtype, source, submit, inference_totals)


if __name__ == "__main__":
    run(cfg.parse_args())
