from queue import Queue
from threading import Thread

import torch

from .buffer import InferInputBatch


class _Transfer:
    """传输完成后在独立线程交还缓冲区。阻塞的引擎调用由 stop 唤醒。"""

    def __init__(self, engine, device, name):
        self.engine = engine
        self.device = device
        self.stream = torch.cuda.Stream(device=device)
        self.pending = Queue()
        self.worker = Thread(target=self._run, name=name)
        self.error = None

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.pending.put(None)
        self.worker.join()
        # 异常可能发生在异步拷贝提交后、完成事件入队前。
        if exc_type or self.error:
            self.engine.stop()
            self.stream.synchronize()
        if self.error and exc_type is None:
            raise self.error

    def _run(self):
        raise NotImplementedError

    def _fail(self, error):
        if self.error is None:
            self.error = error
            self.engine.stop()


class InferInputLoader(_Transfer):
    def __init__(self, engine, device):
        super().__init__(engine, device, "infer-upload")
        self.exhausted = False

    def __iter__(self):
        return self

    def __next__(self):
        if self.exhausted:
            raise StopIteration
        batch = self.engine.next_infer_input_batch()
        if batch is None:
            self.exhausted = True
            raise StopIteration
        with torch.cuda.stream(self.stream):
            upload_done = torch.cuda.Event(blocking=True)
            result = InferInputBatch(
                batch.batch_id,
                batch.states.to(self.device, non_blocking=True),
                batch.legal_actions.to(self.device, non_blocking=True),
                batch.legal_action_counts.to(self.device, non_blocking=True),
                upload_done,
            )
            upload_done.record(self.stream)
        self.pending.put((upload_done, batch.batch_id))
        return result

    def _run(self):
        while (item := self.pending.get()) is not None:
            event, batch_id = item
            try:
                event.synchronize()
                self.engine.release_input(batch_id)
            except BaseException as error:
                self._fail(error)


class InferOutputWriter(_Transfer):
    def __init__(self, engine, device, on_batch=None):
        super().__init__(engine, device, "infer-download")
        self.on_batch = on_batch

    def submit(self, batch_id, values, legal_probs, compute_done):
        output = self.engine.acquire_output(batch_id)
        if output is None:
            return False
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(compute_done)
            for dest, src in ((output.values, values), (output.legal_probs, legal_probs)):
                src.record_stream(self.stream)
                dest.copy_(src, non_blocking=True)
            done = self.stream.record_event(torch.cuda.Event(blocking=True))
        self.pending.put((done, batch_id, len(values)))
        return True

    def _run(self):
        while (item := self.pending.get()) is not None:
            event, batch_id, size = item
            try:
                event.synchronize()
                self.engine.submit_output(batch_id)
                if self.on_batch is not None:
                    self.on_batch(size)
            except BaseException as error:
                self._fail(error)
