from __future__ import annotations

from typing import Callable

from .contract import Compressor


METHODS: dict[str, Callable[[], Compressor]] = {}


def register(name: str):
    def deco(factory: Callable[[], Compressor]):
        if name in METHODS:
            raise ValueError(f"duplicate method registration: {name}")
        METHODS[name] = factory
        return factory

    return deco


def get_compressor(name: str) -> Compressor:
    if name not in METHODS:
        raise KeyError(f"unknown method {name!r}")
    return METHODS[name]()
