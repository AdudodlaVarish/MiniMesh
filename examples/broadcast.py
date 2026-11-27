import torch
import torch.distributed as dist

from examples.first_collective import initialize
from minimesh.collectives import broadcast


def main() -> None:
    initialize("gloo")
    try:
        rank = dist.get_rank()
        source = min(1, dist.get_world_size() - 1)
        value = torch.tensor([rank + 1], dtype=torch.int64)
        reference = value.clone()

        broadcast(value, source=source)
        dist.broadcast(reference, src=source)
        torch.testing.assert_close(value, reference)

        print(f"rank {rank}: {value.tolist()} from rank {source} (check passed)", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
