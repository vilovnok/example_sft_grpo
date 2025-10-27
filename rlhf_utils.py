import os
import torch

from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
from vllm.distributed.utils import StatelessProcessGroup
from vllm import LLM, SamplingParams




class WorkerExtension:
    def init_weight_update_group(
        self, master_address, master_port, rank_offset, world_size
    ):
        from vllm.distributed.parallel_state import get_world_group

        rank = get_world_group().rank + rank_offset
        self.model_update_group = stateless_init_process_group(
            master_address,
            master_port,
            rank,
            world_size,
            self.device,
        )
    

    def update_weight(self, name: str, dtype: torch.dtype, shape: torch.Size):
        weight_tensor = torch.empty(shape, dtype=dtype, device=self.device)
        self.model_update_group.broadcast(weight_tensor, src=0, stream=torch.cuda.current_stream())
        self.model_runner.model.load_weights(weights=[(name, weight_tensor)])
        del weight_tensor


    def check_weights_changed(self):
        weights_updated = True
        for name, p in self.model_runner.model.named_parameters():
            weights_updated = weights_updated and torch.allclose(p, torch.zeros_like(p))
        return weights_updated
