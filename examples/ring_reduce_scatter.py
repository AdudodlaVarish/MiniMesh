import torch
import torch.distributed as dist

from examples.first_collective import initialize
from minimesh.collectives import ring_reduce_scaller


def main() -> None:
    initialize("gloo")
    try:
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        for count in (3, 5):
            local = torch.arange(1, count + 1, dtype=torch.int64) + rank * count
            reference = local.clone()
            dist.all_reduce(reference, op=dist.ReduceOp.SUM)

            chunk_size = (count + world_size - 1) // world_size
            padding = reference.new_zeros(world_size * chunk_size - count)
            expected = torch.cat((reference, padding)).view(world_size, chunk_size)
            shard = ring_reduce_scaller(local)
            torch.testing.assert_close(shard, expected[rank], rtol=0, atol=0)

            print(f"rank {rank}, {count} elements: {shard.tolist()} (check passed)", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
