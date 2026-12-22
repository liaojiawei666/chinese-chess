import torch

from .transfer import InferInputLoader, InferOutputWriter


class InferenceWorker:
    def __init__(self, predict):
        self.predict = predict
        self.batches = self.positions = 0

    def _count(self, size):
        self.batches += 1
        self.positions += size

    @torch.inference_mode()
    def run(self, engine):
        predict = self.predict
        if predict.device.type == "cuda":
            compute = torch.cuda.Stream(device=predict.device)
            compute.wait_event(predict.prepared)
            loader = InferInputLoader(engine, predict.device)
            writer = InferOutputWriter(engine, predict.device, self._count)
            with loader, writer, torch.cuda.stream(compute):
                for batch in loader:
                    batch.wait_on(compute)
                    values, probs = predict(batch)
                    if not writer.submit(batch.batch_id, values, probs, compute.record_event()):
                        break
            return

        while (batch := engine.next_infer_input_batch()) is not None:
            try:
                values, probs = predict(batch)
                n, m = len(batch.states), len(batch.legal_actions)
                if values.shape != (n,) or probs.shape != (m,):
                    raise ValueError("invalid inference response length")
                output = engine.acquire_output(batch.batch_id)
                if output is not None:
                    output.values.copy_(values)
                    output.legal_probs.copy_(probs)
                    engine.submit_output(batch.batch_id)
                self._count(n)
            finally:
                engine.release_input(batch.batch_id)
