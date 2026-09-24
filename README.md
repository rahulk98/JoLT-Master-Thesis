# KV-cache tensor decomposition and JoLT compression

Code for compressing the key-value (KV) cache of causal language models with tensor decompositions, and for a spectral study of the cache tensor's format and structure. The repository contains no model weights, datasets, caches or result files.

This work is Rahul Krishnan's Master's thesis (M.Sc. Data Science) at Universität Trier, supervised by Prof. Dr. Volker Schulz.

- Paper 1: [Tensor Decomposition of Transformer Key-Value Caches: Spectral Structure and Format Comparison](https://arxiv.org/abs/2609.28029)

To use JoLT as a library rather than reproduce the papers, see [flashjolt](https://github.com/rahulk98/flashjolt).

## Install

Linux with an NVIDIA GPU and a CUDA 12.1 compatible driver, Python 3.12 or newer.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
```

`requirements.txt` pins PyTorch 2.5.1 with CUDA 12.1 wheels and transformers 5.5.4. `pyproject.toml` declares the same dependencies without the CUDA-specific wheel index, so `python -m pip install -e .` also works once `requirements.txt` has installed the CUDA build of torch.

## Layout

- `kv_extraction/`: model and tokenizer loading, dataset chunk loaders, and hooks that capture the prefill KV cache.
- `kv_compress/`: the compression library: Tucker decompositions, Lagrangian rank and bit allocators, layer grouping, the rotated low-bit residual, the Hugging Face cache integration and the FlashJoLT fused decode kernel.
- `kv_methods/`: the common compressor interface, the method registry, and a Hugging Face cache adapter for any registered method.
- `baselines/`: vendored and reimplemented baseline compression methods.
- `experiments/paper1_structure/`: experiment code and README for Paper 1.

## Models

`download_models.py` downloads the models used by the experiments into `models/<name>`.

```bash
HF_TOKEN=... python download_models.py
```

## Citation

```bibtex
@article{krishnan2026tensor,
  title   = {Tensor Decomposition of Transformer Key-Value Caches: Spectral Structure and Format Comparison},
  author  = {Krishnan, Rahul and Schulz, Volker},
  year    = {2026},
  eprint  = {2609.28029},
  archivePrefix = {arXiv}
}
```

## License

MIT license, see `LICENSE`. Some baselines vendor excerpts of third-party code under their own licenses, see `baselines/LICENSES/NOTICE`.
