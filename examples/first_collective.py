import argparse 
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
        backend = backend,
        init_method="env://",
        timeout=timedelta(seconds=30)
    )

    return device

def sum_and_share(value: torch.Tensor, rank: int, world_size: int):

    if rank != 0:
        dist.send(value, dst=0)
        dist.recv(value, src=0)
        return 

    incoming = torch.empty_like(value)
    for peer in range(1, world_size):
        dist.recv(incoming, src=peer)
        value.add_(incoming)

    for peer in range(1, world_size):
        dist.send(value, dst=peer)

def main():
    parser = argparse.ArgumentParser(description="Sum scalars across workers.")
    parser.add_argument("--backend", choices=("gloo", "nccl"), default="gloo")
    args = parser.parse_args()

    device = initialize(args.backend)
    try:
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        value = torch.tensor([rank + 1], dtype=torch.int64, device = device)
        sum_and_share(value, rank, world_size)

        result = value.item()
        expected = world_size * (world_size + 1) // 2

        if result != expected:
            raise RuntimeError(f"Rank {rank} got {result}, expected {expected}")
        
        print(f"rank {rank}: {result}", flush=True)

    finally:
        dist.destroy_process_group()

if __name__ == "__main__":
    main()