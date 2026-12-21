import os
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf
from transformers import set_seed

from .collator import WhisperDataCollator
from wazobia.data.setup import setup_dataset
from .metrics import setup_metrics
from .model import setup_processor_and_model
from .trainer import setup_trainer
from .tools import  average_checkpoints_and_upload

import logging

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)


@hydra.main(version_base=None, config_path="configs", config_name="whisper_small")
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))

    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    print(f"Starting run | seed={seed} | rank={rank} | world_size={world_size}")

    processor, model = setup_processor_and_model(cfg.model)

    train_ds, valid_ds, test_ds = setup_dataset(cfg, rank, world_size)

    data_collator = WhisperDataCollator(
        processor=processor,
        sampling_rate=int(cfg.model.train_ds.get("sample_rate", 16_000))
    )

    compute_metrics = setup_metrics(processor)

    trainer = setup_trainer(
        model=model,
        processor=processor,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        cfg=cfg
    )

    resume_ckpt = cfg.trainer.get("resume_from_checkpoint", None)
    if resume_ckpt == "auto":
        output_dir = Path(cfg.trainer.output_dir)
        has_ckpts = any(output_dir.glob("checkpoint-*")) if output_dir.exists() else False
        resume_ckpt = True if has_ckpts else None

    trainer.train(resume_from_checkpoint=resume_ckpt)

    if rank == 0:
        trainer.save_model()
        processor.save_pretrained(cfg.trainer.output_dir)

    if test_ds is not None and cfg.trainer.get("do_test", False):
        test_metrics = trainer.evaluate(eval_dataset=test_ds, metric_key_prefix="test")
        print(f"Test Metrics: {test_metrics}")
        if rank == 0:
            trainer.log_metrics("test", test_metricss)
            trainer.save_metrics("test", test_metrics)

    if rank == 0 and cfg.get("avg_top_k", 0) > 1:
        average_checkpoints_and_upload(cfg)


if __name__ == "__main__":
    main()