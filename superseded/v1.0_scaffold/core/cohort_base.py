from abc import ABC, abstractmethod
from typing import List, Tuple
import numpy as np

class CohortBase(ABC):
    """Abstract base class for cohorts (datasets)."""
    
    def __init__(self, name: str):
        self.name = name
    
    @property
    @abstractmethod
    def n_samples(self) -> int:
        """Return number of samples in cohort."""
        pass
    
    @property
    @abstractmethod
    def sample_ids(self) -> List[str]:
        """Return list of sample IDs."""
        pass
    
    @abstractmethod
    def load_images(self, indices: List[int] = None) -> np.ndarray:
        """Load images, optionally filtered by indices."""
        pass
    
    @abstractmethod
    def get_metadata(self, index: int) -> dict:
        """Get metadata for a sample (scanner, patient, plane, etc.)."""
        pass
    
    def __repr__(self):
        return f"{self.__class__.__name__}(name={self.name}, n_samples={self.n_samples})"
