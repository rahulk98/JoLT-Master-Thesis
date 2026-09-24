__all__ = [
    "CompressedKVCache",
    "CompressedCacheConfig",
]


def __getattr__(name: str):
    if name in ("CompressedKVCache", "CompressedCacheConfig"):
        from .integration import CompressedCacheConfig, CompressedKVCache

        return {"CompressedKVCache": CompressedKVCache, "CompressedCacheConfig": CompressedCacheConfig}[name]
    raise AttributeError(f"module 'kv_compress' has no attribute {name!r}")
