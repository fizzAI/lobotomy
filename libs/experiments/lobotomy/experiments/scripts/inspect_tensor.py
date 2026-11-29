#!/usr/bin/env python3
"""
Simple script to load and inspect safetensors files.
Shows tensor names, shapes, dtypes, and other metadata.
"""

import math
import sys

from cached_path import cached_path
from safetensors import safe_open


def inspect_safetensors(file_path, show_values=False):
    """Load and inspect a safetensors file."""

    file_path = cached_path(file_path)

    # pytorch tensors are requested when their values are shown, since numpy has no bfloat16.
    with safe_open(file_path, framework="pt" if show_values else "numpy") as f:
        if metadata := f.metadata():
            print(f"metadata: {metadata}")

        total_params = 0
        for key in f:
            if show_values:
                tensor = f.get_tensor(key)
                shape, dtype = tuple(tensor.shape), str(tensor.dtype)
                num_params = math.prod(shape)
                values = tensor.flatten()[:8].tolist()
                print(f"{key}  shape={shape}  dtype={dtype}  values={values}")
            else:
                header = f.get_slice(key)
                shape, dtype = tuple(header.get_shape()), header.get_dtype()
                num_params = math.prod(shape)
                print(f"{key}  shape={shape}  dtype={dtype}")
            total_params += num_params

        print(f"total parameters: {total_params}")


def main():
    if len(sys.argv) < 2:
        sys.exit(1)

    file_path = sys.argv[1]
    show_values = "--values" in sys.argv
    inspect_safetensors(file_path, show_values=show_values)


if __name__ == "__main__":
    main()
