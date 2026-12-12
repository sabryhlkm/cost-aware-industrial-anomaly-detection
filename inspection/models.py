"""Classical appearance template and Anomalib raw PatchCore inference."""
import numpy as np
import torch
from anomalib.models.image.patchcore.torch_model import PatchcoreModel

from inspection.template import Template, template_features


class PatchCore:
    def __init__(self, config, device):
        self.device = torch.device(device)
        self.model = PatchcoreModel(layers=config["layers"], backbone=config["backbone"],
                                    pre_trained=True, num_neighbors=config["neighbors"]).to(self.device)
        self.model.feature_extractor.eval()
        self.model.requires_grad_(False)
        self.mean = torch.tensor([.485, .456, .406], device=self.device)[None, :, None, None]
        self.std = torch.tensor([.229, .224, .225], device=self.device)[None, :, None, None]

    def batch(self, rgb_images):
        tensor = torch.from_numpy(np.stack(rgb_images)).to(self.device).permute(0, 3, 1, 2)
        return (tensor.float() / 255 - self.mean) / self.std

    @torch.inference_mode()
    def fit(self, images, batch_size, ratio):
        self.model.train()
        self.model.feature_extractor.eval()
        embeddings = [self.model(self.batch(images[i:i+batch_size]))
                      for i in range(0, len(images), batch_size)]
        self.model.memory_bank = torch.cat(embeddings)
        before, dimensions = self.model.memory_bank.shape
        del embeddings
        self.model.subsample_embedding(sampling_ratio=ratio)
        self.model.eval()
        after = len(self.model.memory_bank)
        return dict(patches_before=before, patches_after=after, embedding_dimensions=dimensions,
                    actual_ratio=after/before, bank_bytes=self.model.memory_bank.numel()*4)

    def save(self, path):
        torch.save(self.model.memory_bank.cpu().clone(), path)

    def load(self, path):
        self.model.memory_bank = torch.load(path, weights_only=True, map_location=self.device)
        self.model.eval()
        return self

    @torch.inference_mode()
    def __call__(self, rgb):
        result = self.model(self.batch([rgb]))
        return float(result.pred_score.item()), result.anomaly_map.squeeze().cpu().numpy()
