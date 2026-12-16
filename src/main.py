import torch

import config as cfg
from evaluation import background_evaluation
from network import PolicyValueNet
from train import train


def run(options: cfg.RunConfig):
    options.apply()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    with background_evaluation(options, device, dtype) as submit:
        train(PolicyValueNet(), device, dtype, options, submit)


if __name__ == "__main__":
    run(cfg.parse_args())
