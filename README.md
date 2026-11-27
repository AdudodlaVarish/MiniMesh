# MiniMesh

## Local CPU setup

This setup uses Python 3.14 and Bash. Run these commands from the project root to keep the CPU development tools in a local virtual environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'torch==2.14.1' --index-url https://download.pytorch.org/whl/cpu
python -m pip install 'pytest==9.2.0'
python -m pip check
python -c 'import torch; import torch.distributed as dist; assert dist.is_gloo_available(); print(torch.__version__, "Gloo available")'
python -m pytest --version
```

To check that the local environment permits three workers to form a Gloo process group, run this smoke test from the activated environment. It needs local TCP sockets for rendezvous and communication.

```bash
timeout 30s torchrun --standalone --nproc-per-node=3 --no-python python -c '
import os
from datetime import timedelta
import torch.distributed as dist

dist.init_process_group("gloo", timeout=timedelta(seconds=5))
try:
    assert dist.get_world_size() == 3
    assert dist.get_rank() == int(os.environ["RANK"])
    print(f"rank {dist.get_rank()} joined Gloo", flush=True)
finally:
    dist.destroy_process_group()
'
```

The first M0 example will launch three workers with `torchrun`. Each worker will start with its own scalar tensor, and all three will finish with a copy of the sum, `6`.
