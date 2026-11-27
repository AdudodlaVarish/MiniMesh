import torch
import torch.distributed as dist

from examples.first_collective import initialize
from minimesh.collectives import centralized_all_reduce_, broadcast, all_gather

def check_all_reduce_against_native(tensor: torch.Tensor) -> None:
    reference = tensor.clone()
    centralized_all_reduce_(tensor)
    dist.all_reduce(reference, op=dist.ReduceOp.SUM)
    torch.testing.assert_close(reference, tensor)

def main() -> None:

    initialize("gloo")
    try:
        rank = dist.get_rank()
        integers = torch.arange(1, 4, dtype=torch.int64) + 3 * rank 
        check_all_reduce_against_native(integers)

        generator = torch.Generator().manual_seed(rank + 100)
        floats = torch.randn((2, 3), generator=generator, dtype=torch.float32)
        check_all_reduce_against_native(floats)

        world_size = dist.get_world_size()
        local = torch.arange(1, 4, dtype=torch.int64) + 3 * rank
        expected = torch.arange(1, 3 * world_size + 1, dtype=torch.int64)
        expected = expected.reshape(world_size, 3)

        torch.testing.assert_close(all_gather(local), expected, rtol=0, atol=0)

        if dist.get_world_size() > 1:

            value = torch.tensor([dist.get_rank() + 1])
            reference = value.clone()

            broadcast(value, source=1)
            dist.broadcast(reference, src=1)
            torch.testing.assert_close(value, reference)
            
            shape = (1, 3) if rank == 1 else (3,)
            try:
                centralized_all_reduce_(torch.zeros(shape))
            except ValueError:
                pass
            else:
                raise AssertionError("Expected every rank to reject the mismatched shapes")

        print(f"rank {rank}: {integers.tolist()} (checks passed)", flush=True)

    finally:
        dist.destroy_process_group()

if __name__ == "__main__":
    main()