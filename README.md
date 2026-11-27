# MiniMesh

MiniMesh is a PyTorch-based testbed for collective communication. It implements centralized and ring algorithms using point-to-point messaging and provides runnable examples that check their results on CPU.

PyTorch supplies tensors, process groups, and point-to-point send and receive operations. MiniMesh implements the message ordering, chunking, and reduction that turn those operations into collectives.

## CPU quickstart

From the repository root on Linux, create a virtual environment and install the CPU build of PyTorch followed by MiniMesh. The `dev` extra installs pytest for development. [PyTorch installation guide](https://pytorch.org/get-started/previous-versions/)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'torch==2.14.1' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[dev]'
```

The quickstart was verified on Linux with Python 3.14.7 and PyTorch `2.14.1+cpu`.

Launch three independent workers. Each rank starts with `rank + 1`. Rank 0 receives the other two values, adds them to its own, and sends the sum back.

```bash
torchrun --standalone --nproc-per-node=3 --module examples.first_collective --backend gloo
```

Each rank should report `6`. The order of the lines can vary.

```text
rank 0: 6
rank 1: 6
rank 2: 6
```

## Collective examples

Run the ring all-reduce example to compare the custom result with PyTorch's SUM. The three ranks each get `[12, 15, 18]`, and the example also checks a padded matrix input.

```bash
torchrun --standalone --nproc-per-node=3 --module examples.ring_all_reduce
```

Use the same command with any of the module names below. The examples contain their own correctness checks. You can run them with one, two, or three workers.

| Collective | Example module | Result |
| --- | --- | --- |
| Centralized all-reduce | `examples.tensor_all_reduce` | Sum written to each input |
| Broadcast | `examples.broadcast` | Source tensor copied into each input |
| Centralized all-gather | `examples.all_gather` | New tensor stacked in rank order |
| Ring reduce-scatter | `examples.ring_reduce_scatter` | Rank `r` gets reduced chunk `r` |
| Ring all-gather | `examples.ring_all_gather` | New tensor stacked in rank order |
| Ring all-reduce | `examples.ring_all_reduce` | Sum written to each input with its original shape |

## CPU tests

After installing the `dev` extra, run `python -m pytest -q` from the repository root. The suite launches local Gloo groups with one, two, and three workers and shows the worker logs on failure.

## Current scope

The tensor APIs in `minimesh.collectives` accept contiguous CPU tensors with `requires_grad=False` and dtype `int32`, `int64`, `float32`, or `float64`. All ranks must call collectives in the same order with matching shapes and dtypes. Broadcast also requires an agreed source rank.

Ring all-reduce uses `P - 1` rounds of reduce-scatter followed by `P - 1` rounds of all-gather for `P` ranks. For an evenly split `N`-byte input, each rank sends `2 * (P - 1) / P * N` payload bytes across the two phases. Padding and validation messages add to that traffic.

GPU validation on LS6, performance measurements, and tensor-parallel inference are planned milestones.
