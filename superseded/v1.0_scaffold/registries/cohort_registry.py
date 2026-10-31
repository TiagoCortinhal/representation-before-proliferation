from typing import Dict, Type
from ..core.cohort_base import CohortBase

class CohortRegistry:
    """Factory pattern for cohorts."""
    
    _registry: Dict[str, Type[CohortBase]] = {}
    
    @classmethod
    def register(cls, name: str, cohort_class: Type[CohortBase]):
        """Register a cohort class."""
        cls._registry[name] = cohort_class
    
    @classmethod
    def get(cls, name: str) -> Type[CohortBase]:
        """Get cohort class by name."""
        if name not in cls._registry:
            raise ValueError(f"Unknown cohort: {name}. Available: {list(cls._registry.keys())}")
        return cls._registry[name]
    
    @classmethod
    def list(cls) -> list:
        """List all registered cohorts."""
        return list(cls._registry.keys())
    
    @classmethod
    def instantiate(cls, name: str, **kwargs) -> CohortBase:
        """Instantiate a cohort by name."""
        cohort_class = cls.get(name)
        return cohort_class(**kwargs)
