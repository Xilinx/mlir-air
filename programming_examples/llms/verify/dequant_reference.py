# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Build the `--ref dequant` reference for accuracy.py.

The reference is the HF bf16 checkpoint with every weight the NPU runs in
quantized form replaced by those same values, dequantized. Scored against it,
an NPU model's KL divergence measures the implementation alone; scored against
the plain checkpoint, it also includes what the weight format costs.

Which tensors to replace, and with what, is the adapter's knowledge: a bundle
can carry a quantized tensor the NPU path never reads, or the decode can
requantize a tensor the bundle stores in bf16. Adapters therefore list the
weights explicitly rather than having every quantized tensor in a file swapped
in.
"""

from __future__ import annotations

from typing import Callable, Iterable

import numpy as np

LM_HEAD = "lm_head.weight"


def load_bf16(hf_ref_model: str, trust_remote_code: bool = False):
    """`hf_ref_model` in bf16 on the CPU. `trust_remote_code` runs the Python
    implementation the checkpoint ships; an adapter opts in to it for a
    checkpoint whose model Transformers does not implement. The reference may
    run under an older pinned Transformers (an adapter's reference_python()),
    which names the dtype argument `torch_dtype`."""
    import torch
    import transformers
    from transformers import AutoModelForCausalLM

    version = tuple(int(v) for v in transformers.__version__.split(".")[:2])
    dtype = "dtype" if version >= (4, 56) else "torch_dtype"
    return AutoModelForCausalLM.from_pretrained(
        hf_ref_model,
        low_cpu_mem_usage=True,
        trust_remote_code=trust_remote_code,
        **{dtype: torch.bfloat16},
    )


def load_reference(hf_ref_model: str, adapter, trust_remote_code: bool = False):
    """The bf16 reference of `adapter`: its own load_bf16(hf_ref_model) if it
    has one, for a checkpoint Transformers loads only with adjustments, else
    load_bf16."""
    own = getattr(adapter, "load_bf16", None)
    if own is not None:
        return own(hf_ref_model)
    return load_bf16(hf_ref_model, trust_remote_code)


def dequantized_reference(
    hf_ref_model: str,
    weights: Iterable[tuple[str, Callable[[tuple], np.ndarray]]],
    trust_remote_code: bool = False,
    model=None,
):
    """`hf_ref_model` in bf16 with each named parameter set to `fn(shape)`.

    `weights` yields (HF parameter name, fn taking the parameter's shape and
    returning float values of that shape). Replacing `lm_head.weight` unties it
    from the input embedding first, because the NPU head can be quantized while
    the embedding lookup stays bf16. `trust_remote_code` as load_bf16. `model`:
    the bf16 model already loaded, for a checkpoint load_bf16 cannot load as
    it stands.
    """
    import torch

    if model is None:
        model = load_bf16(hf_ref_model, trust_remote_code)
    params = dict(model.named_parameters())
    n = 0
    with torch.no_grad():
        for name, fn in weights:
            if name == LM_HEAD:
                target = model.get_output_embeddings().weight
            elif name in params:
                target = params[name]
            else:
                # A renamed HF parameter would otherwise stay bf16 silently.
                raise KeyError(f"{hf_ref_model} has no parameter {name}")
            shape = tuple(target.shape)
            values = np.ascontiguousarray(fn(shape), dtype=np.float32)
            if values.shape != shape:
                raise ValueError(f"{name}: got {values.shape}, model has {shape}")
            if name == LM_HEAD:
                replace_head(model, values)
            else:
                # copy_ converts in place, without a bf16 temporary the size
                # of the weight.
                target.copy_(torch.from_numpy(values))
            del values
            n += 1
    print(f"[dequant_reference] replaced {n} weights in {hf_ref_model}")
    return model


def replace_head(model, values: np.ndarray):
    """Set `model`'s LM head to `values`, untied from the input embedding."""
    import torch

    head = torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32))
    model.get_output_embeddings().weight = torch.nn.Parameter(head.to(torch.bfloat16))
    model.config.tie_word_embeddings = False
