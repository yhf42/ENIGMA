import argparse
import sys
from pathlib import Path
from typing import List, Optional

from mlm.utils.utils import (
    _extract_override,
    _find_latest_run_dir,
    _has_override,
    _parse_bool,
    _run,
)


def _load_cfg_value(overrides: List[str], key: str, config_name: str = "mlm_qwen3_cls") -> Optional[str]:
    """Read config value from overrides or config file defaults."""
    val = _extract_override(overrides, key)
    if val is not None:
        return val
    from omegaconf import OmegaConf
    cfg_dir = Path(__file__).parent.parent / "configs"
    cfg_name = Path(config_name)
    candidates = [cfg_dir / config_name]
    if cfg_name.suffix not in {".yaml", ".yml"}:
        candidates.extend([cfg_dir / f"{config_name}.yaml", cfg_dir / f"{config_name}.yml"])
    cfg_path = next((p for p in candidates if p.exists()), candidates[0])
    if cfg_path.exists():
        cfg = OmegaConf.load(cfg_path)
        return OmegaConf.select(cfg, key, default=None)
    return None


def _find_best_checkpoint(run_dir: Path) -> Optional[Path]:
    release_best = run_dir / "ckpt-best.val.auc"
    if release_best.is_dir():
        return release_best
    best_by_metric = {}
    for p in run_dir.iterdir():
        if not p.is_dir():
            continue
        parsed = None
        for prefix in ("checkpoint-best_", "best_"):
            if p.name.startswith(prefix):
                raw = p.name[len(prefix):]
                if "-" in raw:
                    metric, score_raw = raw.rsplit("-", 1)
                    try:
                        parsed = (metric, float(score_raw))
                    except ValueError:
                        parsed = None
                break
        if parsed is None:
            continue
        metric, score = parsed
        prev = best_by_metric.get(metric)
        if prev is None or score > prev[0]:
            best_by_metric[metric] = (score, p)

    for metric in ("val_auc", "f1_macro"):
        picked = best_by_metric.get(metric)
        if picked is not None:
            return picked[1]
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Run mm cls sft/test control pipeline.")
    parser.add_argument("--sft", type=_parse_bool, default=True)
    parser.add_argument("--test", type=_parse_bool, default=True)
    parser.add_argument("--test_extra_args", type=str, default=None)
    args, overrides = parser.parse_known_args()

    project_root = Path(__file__).resolve().parents[1]

    if args.sft:
        _run([sys.executable, "-m", "mlm.train_sft", *overrides], project_root)

    if args.test:
        test_overrides = list(overrides)
        if not _has_override(overrides, "swift.extra_args") and not args.test_extra_args:
            test_overrides.append("swift.extra_args=[]")
        if args.test_extra_args:
            test_overrides.append(f"swift.extra_args={args.test_extra_args}")
        if args.sft:
            output_dir = _extract_override(overrides, "project.output_dir") or "outputs"
            exp_name = _extract_override(overrides, "project.exp_name") or "ENIGMA-qwen3-4BI"
            group = _load_cfg_value(overrides, "wandb.group")
            output_dir_path = Path(output_dir)
            if not output_dir_path.is_absolute():
                output_dir_path = (project_root / output_dir_path).resolve()
            if group:
                sft_root = (output_dir_path / group / exp_name).resolve()
            else:
                sft_root = (output_dir_path / exp_name).resolve()
            latest_run = _find_latest_run_dir(sft_root)
            if latest_run is None:
                raise RuntimeError(f"No run directory found under {sft_root}")
            ckpt_best = _find_best_checkpoint(latest_run)
            ckpt_last = latest_run / "checkpoint-last"
            if ckpt_best is not None:
                latest_ckpt = ckpt_best
            elif ckpt_last.exists():
                latest_ckpt = ckpt_last
            else:
                raise RuntimeError(
                    f"No ckpt-best.val.auc or checkpoint-last found under {latest_run}"
                )
            test_overrides.append(f"infer.adapters={latest_ckpt}")
            if not _has_override(overrides, "infer.result_path"):
                test_overrides.append(f"infer.result_path={latest_run / 'infer_result.jsonl'}")
            if not _has_override(overrides, "test.metrics_output_path"):
                test_overrides.append(f"test.metrics_output_path={latest_run / f'test_metrics-{latest_ckpt.name}.csv'}")
        _run([sys.executable, "-m", "mlm.test", *test_overrides], project_root)


if __name__ == "__main__":
    main()
