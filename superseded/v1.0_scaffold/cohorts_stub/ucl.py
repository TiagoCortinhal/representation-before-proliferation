from ..core.cohort_base import CohortBase
from ..cohorts_old.ucl import *
import numpy as np

class UCLCohort(CohortBase):
    """UCL cohort wrapper."""
    
    def __init__(self, name: str = "UCL"):
        super().__init__(name)
        self.loader = UCLLoader()
    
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
