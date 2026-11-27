import torch
import torch.distributed as dist 

SUM_DTYPES = (torch.int32, torch.int64, torch.float32, torch.float64)

def _check_matching_inputs(
    tensor: torch.Tensor, rank: int, world_size: int, *, source: int | None = None
) -> None:

    supported = (
        tensor.device.type == "cpu"
        and tensor.layout == torch.strided
        and not tensor.is_nested
        and tensor.is_contiguous()
        and tensor.dtype in SUM_DTYPES
        and not tensor.requires_grad
        and (source is None or 0 <= source < world_size)
    )

    signature_values = []
    if supported:
        signature_values = [SUM_DTYPES.index(tensor.dtype), *tensor.shape]
        if source is not None:
            signature_values.append(source)

    signature = torch.tensor(signature_values, dtype=torch.int64, device="cpu")
    length = signature.new_empty(1)
    verdict = signature.new_empty(1)

    if rank == 0:
        compatible = supported
        for peer in range(1, world_size):
            dist.recv(length, src=peer)
            peer_signature = signature.new_empty(length.item())
            if peer_signature.numel():
                dist.recv(peer_signature, src=peer)
            compatible = compatible and torch.equal(signature, peer_signature)

        verdict.fill_(compatible)
        for peer in range(1, world_size):
            dist.send(verdict, dst=peer)  

    else:
        length.fill_(signature.numel())
        dist.send(length, dst=0)
        if supported:
            dist.send(signature, dst = 0)
        dist.recv(verdict, src=0)

    if not verdict.item():
        if source is not None:
            raise ValueError(
                "Broadcast requires matching supported tensors and the same "
                f"source rank in [0, {world_size}) on every rank."
            )
        raise ValueError("All ranks must provide matching supported tensors.")

@torch.inference_mode()
def centralized_all_reduce_(tensor: torch.Tensor) -> None:

    if dist.get_backend() != "gloo":
        raise ValueError("centralized_all_reduce requires Gloo.")

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    _check_matching_inputs(tensor, rank, world_size)
    if world_size == 1 or tensor.numel() == 0:
        return

    if rank != 0:
        dist.send(tensor, dst=0)
        dist.recv(tensor, src=0)
        return

    incoming = torch.empty_like(tensor)
    for peer in range(1, world_size):
        dist.recv(incoming, src=peer)
        tensor.add_(incoming)

    for peer in range(1, world_size):
        dist.send(tensor, dst=peer)

@torch.inference_mode()
def broadcast(tensor: torch.Tensor, source: int) -> None:

    if dist.get_backend() != "gloo":
        raise ValueError("broadcast requires Gloo.")

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    source_rank = source if isinstance(source, int) else -1
    _check_matching_inputs(tensor, rank, world_size, source=source_rank)

    if world_size == 1 or tensor.numel() == 0:
        return

    if rank != source:
        dist.recv(tensor, src=source)
        return

    for peer in range(world_size):
        if peer != source:
            dist.send(tensor, dst=peer)

@torch.inference_mode()
def all_gather(tensor: torch.Tensor) -> torch.Tensor:

    if dist.get_backend() != "gloo":
        raise ValueError("all_gather requires Gloo.")
    
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    _check_matching_inputs(tensor, rank, world_size)


    gathered = tensor.new_empty((world_size, *tensor.shape))
    if tensor.numel() == 0:
        return gathered
    
    if rank != 0:
        dist.send(tensor, dst=0)
        dist.recv(gathered, src=0)
        return gathered

    gathered[0].copy_(tensor)
    for peer in range(1, world_size):
        dist.recv(gathered[peer], src=peer)

    for peer in range(1, world_size):
            dist.send(gathered, dst=peer)

    return gathered

def ring_reduce_scatter(tensor: torch.Tensor) -> torch.Tensor:

    if dist.get_backend() != "gloo":
        raise ValueError("ring_reduce_scatter requires Gloo.")

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    _check_matching_inputs(tensor, rank, world_size)

    element_count = tensor.numel()
    if world_size == 1 or element_count == 0:
        return tensor.view(-1).clone()

    chunk_size = (element_count + world_size - 1) // world_size
    chunks = tensor.new_zeros((world_size, chunk_size))
    chunks.view(-1)[:element_count].copy_(tensor.view(-1))
    incoming = tensor.new_empty(chunk_size)

    left = (rank - 1) % world_size
    right = (rank + 1) % world_size

    send_index = left
    for _ in range(world_size - 1):
        recv_index = (send_index - 1) % world_size

        receive = dist.irecv(incoming, src=left)
        send = dist.isend(chunks[send_index], dst=right)
        receive.wait()
        send.wait()

        chunks[recv_index].add_(incoming)
        send_index = recv_index

    return chunks[rank].clone()


def ring_all_gather(tensor: torch.Tensor) -> torch.Tensor:

    if dist.get_backend() != "gloo":
        raise ValueError("ring_all_gather requires Gloo.")

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    _check_matching_inputs(tensor, rank, world_size)

    gathered = tensor.new_empty((world_size, *tensor.shape))
    if tensor.numel() == 0:
        return gathered

    gathered[rank].copy_(tensor)
    left = (rank - 1) % world_size
    right = (rank + 1) % world_size

    send_index = rank
    for _ in range(world_size - 1):
        recv_index = (send_index - 1) % world_size

        receive = dist.irecv(gathered[recv_index], src=left)
        send = dist.isend(gathered[send_index], dst=right)
        receive.wait()
        send.wait()

        send_index = recv_index

    return gathered


@torch.inference_mode()
def ring_all_reduce_(tensor: torch.Tensor) -> None:
    
    shard = ring_reduce_scatter(tensor)
    gathered = ring_all_gather(shard)
    summed = gathered.view(-1)[:tensor.numel()].view_as(tensor)
    tensor.copy_(summed)
