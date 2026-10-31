from ..core.encoder_base import EncoderBase
import numpy as np
import torch

class SAMEncoder(EncoderBase):
    """SAM family encoder (SAM, MedSAM, UltraSAM)."""
    
    def __init__(self, model_type: str = "vit_b", **kwargs):
        super().__init__(f"SAM-{model_type}")
        self.model_type = model_type
        try:
            from segment_anything import sam_model_registry
            self.model = sam_model_registry[model_type](checkpoint=None)
            self.model = self.model.to(self.device)
            self.model.eval()
        except ImportError:
            raise ImportError("segment_anything not installed")
    
    @property
    def embedding_dim(self) -> int:
        return 256  # SAM default embedding dim
    
    def extract(self, images: np.ndarray, batch_size: int = 32) -> np.ndarray:
        embeddings = []
        for i in range(0, len(images), batch_size):
            batch = images[i:i+batch_size]
            batch = torch.from_numpy(batch).float().to(self.device)
            with torch.no_grad():
                # SAM image encoder
                emb = self.model.image_encoder(batch)
            embeddings.append(emb.cpu().numpy())
        return np.vstack(embeddings)
