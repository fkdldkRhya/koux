from koux.adapters.base import AdapterError, AdapterRegistry, ModelAdapter
from koux.adapters.mlx import DEFAULT_MLX_MODEL, MlxAdapter
from koux.adapters.openai_compat import OpenAICompatAdapter

registry = AdapterRegistry()
registry.register("openai_compat", OpenAICompatAdapter)
registry.register("mlx", MlxAdapter)

__all__ = [
    "AdapterError",
    "AdapterRegistry",
    "DEFAULT_MLX_MODEL",
    "MlxAdapter",
    "ModelAdapter",
    "OpenAICompatAdapter",
    "registry",
]
