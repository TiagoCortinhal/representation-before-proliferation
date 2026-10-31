from abc import ABC, abstractmethod
import numpy as np
import torch

class EncoderBase(ABC):
    """Abstract base class for encoders (feature extractors)."""
    
    def __init__(self, name: str):
        self.name = name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    @property
    @abstractmethod
    def embedding_dim(self) -> int:
        """Return embedding dimensionality."""
        pass
    
    @abstractmethod
    def extract(self, images: np.ndarray, batch_size: int = 32) -> np.ndarray:
        """Extract embeddings from images. Returns (n_images, embedding_dim)."""
        pass
    
    @property
    def model_type(self) -> str:
        """Return encoder type (timm, sam, vision_transformer, diffusion, etc.)."""
        return self.__class__.__module__.split('.')[-1]
    
    def __repr__(self):
        return f"{self.__class__.__name__}(name={self.name}, dim={self.embedding_dim})"
