import torch

from research.resource_benchmark import tensor_storage


def test_tensor_storage_counts_shared_view_once():
    tensor = torch.arange(8, dtype=torch.float32)
    groups = {"params": [tensor, tensor[1:]], "buffers": [tensor[:2], torch.zeros(1, dtype=torch.int64)]}
    assert tensor_storage(groups) == {"params": 32, "buffers": 8}
