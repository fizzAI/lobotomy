#!/usr/bin/env python3
"""
Simple script to load and inspect safetensors files.
Shows tensor names, shapes, dtypes, and other metadata.
"""

import sys

from cached_path import cached_path
from safetensors import safe_open


def inspect_safetensors(file_path, show_values=False):
    """Load and inspect a safetensors file."""

    file_path = cached_path(file_path)

    # Open the safetensors file
    with safe_open(file_path, framework="pt" if show_values else "numpy") as f:
        # Get metadata if available
        metadata = f.metadata()
        if metadata:
            for key in metadata:
                pass

        # Get all tensor keys
        keys = f.keys()

        # Display info for each tensor

        total_params = 0
        for key in keys:
            if show_values:
                # Load actual tensor for pytorch
                tensor = f.get_tensor(key)
                shape = tuple(tensor.shape)
                str(tensor.dtype)

                # Calculate number of parameters
                num_params = tensor.numel()
                total_params += num_params

                # Show first and last few values
                tensor.flatten()
            else:
                tensor = f.get_slice(key)
                shape = tensor.get_shape()
                tensor.get_dtype()

                # Calculate number of parameters
                num_params = 1
                for dim in shape:
                    num_params *= dim
                total_params += num_params


def main():
    if len(sys.argv) < 2:
        sys.exit(1)

    file_path = sys.argv[1]
    show_values = "--values" in sys.argv
    inspect_safetensors(file_path, show_values=show_values)


if __name__ == "__main__":
    main()
