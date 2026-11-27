"""Check the CPU collectives in real Gloo process groups."""

from contextlib import suppress
import os
from pathlib import Path
import signal
import subprocess
import sys

import pytest
import torch
import torch.distributed as dist

from examples.first_collective import initialize
from minimesh.collectives import (
    all_gather,
    broadcast,
    centralized_all_reduce_,
    ring_all_gather,
    ring_all_reduce_,
    ring_reduce_scatter,
)


@pytest.mark.skipif(
    os.name != "posix" or not (dist.is_available() and dist.is_gloo_available()),
    reason="requires Gloo and POSIX process groups",
)
@pytest.mark.parametrize("world_size", (1, 2, 3))
def test_collectives(world_size: int, tmp_path: Path) -> None:
    worker_script = Path(__file__).resolve()
    command = [
        sys.executable, "-m", "torch.distributed.run", "--standalone",
        f"--nproc-per-node={world_size}", "--run-path", str(worker_script),
    ]
    log_path = tmp_path / "workers.log"
    timeout = 45

    # --run-path keeps the ranks in the launcher's process group for cleanup.
    with (
        log_path.open("w", encoding="utf-8") as log,
        subprocess.Popen(
            command,
            cwd=worker_script.parents[1],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        ) as launcher,
    ):
        try:
            exit_code = launcher.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            exit_code = None
        finally:
            if launcher.returncode is None:
                launcher.terminate()
                try:
                    launcher.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    with suppress(ProcessLookupError):
                        os.killpg(launcher.pid, signal.SIGKILL)

    if exit_code is None:
        pytest.fail(f"Gloo workers timed out after {timeout} seconds\n{log_path.read_text(encoding='utf-8')}")
    assert exit_code == 0, log_path.read_text(encoding="utf-8")


def check_collectives() -> None:
    initialize("gloo")
    try:
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local = (torch.arange(1, 6, dtype=torch.int64) + rank * 5).view(1, 5)
        stacked = torch.arange(1, world_size * 5 + 1).view(world_size, 1, 5)
        summed = local.clone()
        dist.all_reduce(summed, op=dist.ReduceOp.SUM)

        for reduce in (centralized_all_reduce_, ring_all_reduce_):
            actual = local.clone()
            reduce(actual)
            torch.testing.assert_close(actual, summed, rtol=0, atol=0)

        chunk_size = (local.numel() + world_size - 1) // world_size
        padding = summed.new_zeros(chunk_size * world_size - local.numel())
        expected_shards = torch.cat((summed.view(-1), padding)).view(world_size, chunk_size)
        torch.testing.assert_close(ring_reduce_scatter(local), expected_shards[rank])

        for gather in (all_gather, ring_all_gather):
            gathered = gather(local)
            torch.testing.assert_close(gathered, stacked, rtol=0, atol=0)
            gathered.add_(1)
            torch.testing.assert_close(gathered, stacked + 1, rtol=0, atol=0)

        source = world_size - 1
        value = local.clone()
        broadcast(value, source=source)
        torch.testing.assert_close(value, stacked[source], rtol=0, atol=0)

        with pytest.raises(ValueError, match="same source rank"):
            broadcast(local, source=world_size if rank == 0 else source)
        if world_size > 1:
            with pytest.raises(ValueError, match="same source rank"):
                broadcast(local, source=(rank + 1) % world_size)
            with pytest.raises(ValueError):
                ring_all_reduce_(local.view(-1) if rank == 1 else local)

        empty = torch.zeros((0, 2))
        ring_all_reduce_(empty)
        assert empty.shape == (0, 2)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    check_collectives()
