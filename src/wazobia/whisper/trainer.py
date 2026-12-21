import torch
from omegaconf import DictConfig
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)


def setup_trainer(
    model: WhisperForConditionalGeneration,
    processor: WhisperProcessor,
    train_dataset,
    eval_dataset,
    data_collator,
    compute_metrics,
    cfg: DictConfig,
):
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

    training_args = Seq2SeqTrainingArguments(
        output_dir=cfg.trainer.output_dir,
        per_device_train_batch_size=cfg.trainer.get("batch_size", 16),
        per_device_eval_batch_size=cfg.trainer.get("eval_batch_size", 8),
        gradient_accumulation_steps=cfg.trainer.get("grad_accum_steps", 2),
        max_steps=cfg.trainer.get("max_steps", 5000),
        learning_rate=cfg.trainer.get("learning_rate", 1e-5),
        weight_decay=cfg.trainer.get("weight_decay", 1e-2),
        warmup_steps=cfg.trainer.get("warmup_steps", 500),
        lr_scheduler_type="cosine",
        bf16=use_bf16,
        fp16=not use_bf16 and torch.cuda.is_available(),
        gradient_checkpointing=cfg.trainer.get("gradient_checkpointing", True),
        dataloader_num_workers=cfg.trainer.get("num_workers", 4),
        dataloader_pin_memory=True,
        remove_unused_columns=False,  # keeps "audio", "text", "lang" for WhisperDataCollator
        eval_strategy="steps" if eval_dataset is not None else "no",
        eval_steps=cfg.trainer.get("eval_steps", 500),
        predict_with_generate=True,
        generation_max_length=cfg.trainer.get("generation_max_length", 225),
        save_strategy="steps",
        save_steps=cfg.trainer.get("save_steps", 500),
        save_total_limit=cfg.trainer.get("save_total_limit", 3),
        load_best_model_at_end=cfg.trainer.get("load_best_model_at_end", False),
        metric_for_best_model="wer",
        greater_is_better=False,
        logging_steps=cfg.trainer.get("logging_steps", 50),
        report_to=list(cfg.trainer.get("report_to", ["tensorboard"])),
        push_to_hub=cfg.trainer.get("push_to_hub", False),
        hub_model_id=cfg.trainer.get("hub_model_id", None),
        seed=cfg.get("seed", 42),
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        processing_class=processor,
    )

    return trainer
