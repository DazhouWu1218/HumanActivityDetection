from __future__ import annotations

import importlib
from collections.abc import Callable

import torch.nn as nn


MODEL_REGISTRY: dict[str, Callable[[dict], nn.Module]] = {}


def register_model(name: str):
    def decorator(builder: Callable[[dict], nn.Module]):
        if name in MODEL_REGISTRY:
            raise KeyError(f"Model {name!r} is already registered")
        MODEL_REGISTRY[name] = builder
        return builder

    return decorator


def build_model(config: dict) -> nn.Module:
    for module_name in config.get("plugin_modules", []):
        importlib.import_module(module_name)
    name = config["name"]
    if name not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model {name!r}; available: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](config)


from . import deeplab as _deeplab  # noqa: E402,F401
from . import segformer as _segformer  # noqa: E402,F401
from . import unet as _unet  # noqa: E402,F401
