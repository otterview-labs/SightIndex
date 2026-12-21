"""Select pins for the CUDA runtime already present in the approved base image."""

import sys


def requirements_for(torch_version: str, cuda_version: str | None) -> str:
    key = (torch_version.partition("+")[0], cuda_version)
    profiles = {
        ("2.10.0", "12.8"): "requirements.txt",
        ("2.14.1", "13.0"): "requirements.cu130.txt",
    }
    if key not in profiles:
        raise ValueError(f"Unsupported PyTorch/CUDA image: {torch_version} / {cuda_version}")
    return profiles[key]


if __name__ == "__main__":
    if sys.version_info[:2] not in {(3, 11), (3, 12)}:
        sys.exit("The container requires Python 3.11 or 3.12")
    import torch

    print(requirements_for(torch.__version__, torch.version.cuda))
