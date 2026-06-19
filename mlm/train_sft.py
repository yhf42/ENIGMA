import hydra
from omegaconf import DictConfig
from pathlib import Path

from mlm.utils.utils import (
    _finalize_checkpoint,
    _resolve_model_checkpoint,
    _resolve_output_root,
    _resolve_paths,
    _run_stage,
)


@hydra.main(config_path="../configs", config_name="mlm_qwen3_cls", version_base=None)
def main(cfg: DictConfig):
    orig_cwd = Path(hydra.utils.get_original_cwd())
    cfg = _resolve_paths(cfg, orig_cwd)
    use_local_model = _resolve_model_checkpoint(cfg, orig_cwd)
    _run_stage(cfg, orig_cwd, use_local_model=use_local_model)
    output_dir = _resolve_output_root(cfg)
    _finalize_checkpoint(output_dir)


if __name__ == "__main__":
    main()
