from ..core.cohort_base import CohortBase
from ..cohorts_old.african import *
import numpy as np

class AfricanPlanesCohort(CohortBase):
    """African planes cohort wrapper."""
    
    def __init__(self, name: str = "AFRICAN_PLANES"):
        super().__init__(name)
        self.loader = AfricanPlanesLoader()
    
    @property
    def n_samples(self) -> int:
        return len(self.loader.frame_ids)
    
    @property
    def sample_ids(self) -> list:
        return self.loader.frame_ids
    
    def load_images(self, indices: list = None) -> np.ndarray:
        return self.loader.load_images(indices)
    
    def get_metadata(self, index: int) -> dict:
        return self.loader.get_metadata(index)
