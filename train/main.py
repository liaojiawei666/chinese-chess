import torch

import config as cfg
from model import build_model
from training.trainer import Trainer


def run(options: cfg.RunConfig) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    model = build_model(options.model_config)
    Trainer(model, device, dtype, options).run()


if __name__ == "__main__":
    run(cfg.parse_args())
