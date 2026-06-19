# ENIGMA Environment

We share the development environment via a [Singularity](https://docs.sylabs.io/guides/latest/user-guide/) image (`ENIGMA.sif`, ~7.2 GB). The image is built using `singularity build`, which derived from the official `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel` Docker image and installs all Python dependencies into an isolated virtualenv at `/opt/venv`. The resulting `.sif` file is a single read-only, portable container that can be run on any Linux machine with Singularity installed.

## Basic usage

```bash
# Run a one-off Python command inside the container
singularity exec --nv \
  --bind /path/to/project:/path/to/project \
  --pwd /path/to/project \
  envs/ENIGMA.sif \
  python -c "import torch; print(torch.__version__)"
```

- `--nv` passes through NVIDIA GPU drivers.
- `--bind src:dst` mounts host directories into the container. Mount both the project root and any external data paths.
- `--pwd` sets the working directory inside the container.
