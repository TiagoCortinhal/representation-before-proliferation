from ..core.encoder_base import EncoderBase
import numpy as np
import torch

class RADDINOEncoder(EncoderBase):
    """RAD-DINO encoder for medical imaging."""
    
    def __init__(self, **kwargs):
        super().__init__("RAD-DINO")
    
    @property
    def embedding_dim(self) -> int:
        return 768
    
    def extract(self, images: np.ndarray, batch_size: int = 32) -> np.ndarray:
        # Placeholder: actual RAD-DINO extraction logic
        return np.random.randn(len(images), self.embedding_dim).astype(np.float32)
