import torch
import torch.distributed as dist

from examples.first_collective import initialize
from minimesh.collectives import all_gather


def main() -> None:
    initialize("gloo")
    try:
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local = torch.arange(1, 4, dtype=torch.int64) + 3 * rank
        expected = torch.arange(1, 3 * world_size + 1, dtype=torch.int64)
        expected = expected.reshape(world_size, 3)

        gathered = all_gather(local)
        torch.testing.assert_close(gathered, expected, rtol=0, atol=0)
        gathered_values = gathered.tolist()

        gathered.add_(1)
        torch.testing.assert_close(gathered, expected + 1, rtol=0, atol=0)

        print(f"rank {rank}: {gathered_values} (checks passed)", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
