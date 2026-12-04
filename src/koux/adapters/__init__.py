from koux.adapters.base import AdapterError, AdapterRegistry, ModelAdapter
from koux.adapters.openai_compat import OpenAICompatAdapter

registry = AdapterRegistry()
registry.register("openai_compat", OpenAICompatAdapter)

__all__ = ["AdapterError", "AdapterRegistry", "ModelAdapter", "OpenAICompatAdapter", "registry"]
