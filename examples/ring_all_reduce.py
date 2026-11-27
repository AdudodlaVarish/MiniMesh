import torch
import torch.distributed as dist

from examples.first_collective import initialize
from minimesh.collectives import ring_all_reduce_


def check_against_native(
    tensor: torch.Tensor, *, rtol: float = 0, atol: float = 0
) -> None:
    reference = tensor.clone()
    dist.all_reduce(reference, op=dist.ReduceOp.SUM)
    ring_all_reduce_(tensor)
    torch.testing.assert_close(tensor, reference, rtol=rtol, atol=atol)


def main() -> None:
    initialize("gloo")
    try:
        rank = dist.get_rank()
        integers = torch.arange(1, 4, dtype=torch.int64) + 3 * rank
        check_against_native(integers)

        generator = torch.Generator().manual_seed(rank + 100)
        # 25 elements require padding with either two or three ranks.
        matrix = torch.randn((5, 5), generator=generator, dtype=torch.float32)
        check_against_native(matrix, rtol=1e-5, atol=1e-6)

        print(f"rank {rank}: {integers.tolist()} (integer and matrix checks passed)", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
