from ..core.encoder_base import EncoderBase
import numpy as np
import torch

class TimmEncoder(EncoderBase):
    """Timm model encoder (ResNet50, ConvNeXt, etc.)."""
    
    def __init__(self, model_name: str = "resnet50", **kwargs):
        super().__init__(f"Timm-{model_name}")
        self.model_name = model_name
        try:
            import timm
            self.model = timm.create_model(model_name, pretrained=True)
            self.model = self.model.to(self.device)
            self.model.eval()
        except ImportError:
            raise ImportError("timm not installed")
    
    @property
    def embedding_dim(self) -> int:
        return 2048  # ResNet50 default; override per model
    
    def extract(self, images: np.ndarray, batch_size: int = 32) -> np.ndarray:
        embeddings = []
        for i in range(0, len(images), batch_size):
            batch = images[i:i+batch_size]
            batch = torch.from_numpy(batch).float().to(self.device)
            with torch.no_grad():
                emb = self.model(batch)
            embeddings.append(emb.cpu().numpy())
        return np.vstack(embeddings)
