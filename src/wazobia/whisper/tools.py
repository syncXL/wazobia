import json
from pathlib import Path

import torch
from omegaconf import DictConfig
from safetensors.torch import load_file
from transformers import WhisperForConditionalGeneration, WhisperProcessor


def _find_top_k_checkpoints(
    output_dir: Path,
    metric: str = "eval_wer",
    top_k: int = 3,
    greater_is_better: bool = False,
) -> list[Path]:
    state_path = output_dir / "trainer_state.json"
    if not state_path.exists():
        ckpts = sorted(
            output_dir.glob("checkpoint-*"),
            key=lambda p: int(p.name.split("-")[-1])
        )
        if not ckpts:
            raise FileNotFoundError(f"No checkpoints found in {output_dir}")
        state_path = ckpts[-1] / "trainer_state.json"

    with open(state_path, "r") as f:
        state = json.load(f)

    candidates = []
    for entry in state.get("log_history", []):
        if metric in entry and "step" in entry:
            ckpt_dir = output_dir / f"checkpoint-{entry['step']}"
            if ckpt_dir.exists():
                candidates.append((entry[metric]), ckpt_dir)

    if not candidates:
        raise ValueError(
            f"No saved checkpoints with metric '{metric}' found in {output_dir}"
        )

    candidates.sort(key=lambda x: x[0], reverse=greater_is_better)
    return [ckpts for _, ckpt in candidates[:top_k]]

def _load_state_dict_cpu(ckpt_dir: Path) -> dict[str, torch.Tensor]:
    st_path = ckpt_dir / "model.safetensors"
    if st_path.exists():
        return load_file(str(st_path), device="cpu")
    bin_path = ckpt_dir / "pytorch_model.bin"
    if bin_path.exists():
        return torch.load(bin_path, map_location="cpu", weights_only=True)
    raise FileNotFoundError(f"No model weights found in {ckpt_dir}")

def average_checkpoints_and_upload(cfg: DictConfig):
    output_dir = Path(cfg.trainer.output_dir)
    save_dir = Path(cfg.get("averaged_output_dir", output_dir / "averaged"))
    top_k = int(cfg.get("avg_top_k", 3))
    metric = cfg.get("avg_metric", "eval_wer")

    top_ckpts = _find_top_k_checkpoints(
        output_dir,
        metric=metric,
        top_k=top_k,
        greater_is_better=False
    )

    print(f"Averaging top {len(top_ckpts)} checkpoints by {metric}:")
    for c in top_ckpts:
        print(f"  - {c.name}")

    avg_state = {
        k: v.to(torch.float32) for k, v in _load_state_dict_cpu(top_ckpts[0]).items()
    }

    orig_dtypes = {
        k: v.dtype for k, v in _load_state_dict_cpu(top_ckpts[0]).items()
    }

    for ckpt_dir in top_ckpts[1:]:
        state = _load_state_dict_cpu(ckpt_dir)
        for k in avg_state:
            avg_state[k].add_(state[k].to(torch.float32))

    num_ckpts = float(len(top_ckpts))
    for k in avg_state:
        avg_state[k].div_(num_ckpts).to(orig_dtyptes[k])

    best_ckpt =top_ckpts[0]
    processor = WhisperProcessor.from_pretrained(best_ckpt)
    model = WhisperForConditionalGeneration.from_pretrained(best_ckpt, torch_dtype="auto")

    model.load_state_dict(avg_state, strict=False)
    model.tie_weights()

    model.config.use_cache = True

    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(save_dir)
    processor.save_pretrained(save_dir)

    if cfg.trainer.get("push_to_hub", False) and (hub_model_id := cfg.trainer):
        model.push_to_hub(hub_model_id)
        processor.push_to_hub(hub_model_id)

        print(f"Pushed averaged model + processor to https://huggingface.co/{hub_model_id}")

    return processor,  print(f"Pushed averaged model + processor to https://huggingface.co/{hub_model_id}")

    return processor, model