import os
from datetime import timedelta

import torch
import torch.distributed as dist


def initialize(backend: str) -> torch.device:

    device = torch.device("cpu")
    if backend == "nccl":
        if not dist.is_nccl_available():
            raise RuntimeError("The NCCL backend requires a PyTorch build with NCCL support.")
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)

    dist.init_process_group(
        backend=backend,
        init_method="env://",
        timeout=timedelta(seconds=30),
    )
    return device
