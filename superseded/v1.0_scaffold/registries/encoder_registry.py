from typing import Dict, Type
from ..core.encoder_base import EncoderBase

class EncoderRegistry:
    """Factory pattern for encoders."""
    
    _registry: Dict[str, Type[EncoderBase]] = {}
    
    @classmethod
    def register(cls, name: str, encoder_class: Type[EncoderBase]):
        """Register an encoder class."""
        cls._registry[name] = encoder_class
    
    @classmethod
    def get(cls, name: str) -> Type[EncoderBase]:
        """Get encoder class by name."""
        if name not in cls._registry:
            raise ValueError(f"Unknown encoder: {name}. Available: {list(cls._registry.keys())}")
        return cls._registry[name]
    
    @classmethod
    def list(cls) -> list:
        """List all registered encoders."""
        return list(cls._registry.keys())
    
    @classmethod
    def instantiate(cls, name: str, **kwargs) -> EncoderBase:
        """Instantiate an encoder by name."""
        encoder_class = cls.get(name)
        return encoder_class(**kwargs)
