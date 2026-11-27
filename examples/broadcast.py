import torch
import torch.distributed as dist

from examples.first_collective import initialize
from minimesh.collectives import broadcast


def check_rejected_source(value: torch.Tensor, source: int) -> None:
    original = value.clone()
    try:
        broadcast(value, source=source)
    except ValueError as error:
        assert "same source rank" in str(error)
    else:
        raise AssertionError("Every rank must reject invalid broadcast sources")
    torch.testing.assert_close(value, original)


def main() -> None:
    initialize("gloo")
    try:
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        source = min(1, world_size - 1)
        value = torch.tensor([rank + 1], dtype=torch.int64)

        check_rejected_source(value, world_size if rank == 0 else source)
        if world_size > 1:
            check_rejected_source(value, world_size if rank == 1 else source)
            check_rejected_source(value, (rank + 1) % world_size)

        reference = value.clone()
        broadcast(value, source=source)
        dist.broadcast(reference, src=source)
        torch.testing.assert_close(value, reference)

        print(f"rank {rank}: {value.tolist()} from rank {source} (checks passed)", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
