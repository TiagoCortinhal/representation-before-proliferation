from typing import Dict, List
import numpy as np
from .cohort_base import CohortBase
from .encoder_base import EncoderBase

class AnalysisEngine:
    """Orchestrates analysis over any encoder + cohort combination."""
    
    def __init__(self, encoder: EncoderBase, cohort: CohortBase):
        self.encoder = encoder
        self.cohort = cohort
    
    def extract_all(self, batch_size: int = 32) -> np.ndarray:
        """Extract embeddings for all samples in cohort."""
        images = self.cohort.load_images()
        embeddings = self.encoder.extract(images, batch_size=batch_size)
        return embeddings
    
    def compute_agreement(self, other_encoder: EncoderBase) -> float:
        """Compute agreement (cosine similarity) with another encoder."""
        emb1 = self.extract_all()
        
        engine2 = AnalysisEngine(other_encoder, self.cohort)
        emb2 = engine2.extract_all()
        
        # Normalize
        emb1_norm = emb1 / (np.linalg.norm(emb1, axis=1, keepdims=True) + 1e-8)
        emb2_norm = emb2 / (np.linalg.norm(emb2, axis=1, keepdims=True) + 1e-8)
        
        # Cosine similarity (mean across samples)
        similarity = (emb1_norm * emb2_norm).sum(axis=1).mean()
        return similarity
    
    def __repr__(self):
        return f"AnalysisEngine({self.encoder.name} + {self.cohort.name})"
