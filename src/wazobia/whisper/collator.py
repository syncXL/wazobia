from dataclasses import dataclass
from typing import Any

import torch
from transformers import WhisperProcessor

@dataclass
class WhisperDataCollator:
    processor: WhisperProcessor
    sampling_rate: int = 16_000
    decoder_start_token_id: int | None = None

    def __post_init__(self):
        tok = self.processor.tokenizer
        self.sot_id = tok.convert_tokens_to_ids("<|startoftranscript|>")
        self.transcribe_id = tok.convert_tokens_to_ids("<|transcribe|>")
        self.notimestamps_id = tok.convert_tokens_to_ids("<|notimestamps|>")
        self.eos_id = tok.eos_token_id
        self.pad_id = tok.pad_token_id
        if self.decoder_start_token_id is None:
            self.decoder_start_token_id = self.sot_id

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:

        audios = [f["audio"] for f in features]
        batch = self.processor.feature_extractor(
            audios,
            sampling_rate=self.sampling_rate,
            return_tensors="pt"
        )

        tok = self.processor.tokenizer
        labels_seqs = []
        for f in features:
            lang = f["lang"]
            lang_id = tok.convert_tokens_to_ids(f"<|{lang}|>")
            text_ids = tok(f["text"], add_special_tokens=False).input_ids
            seq = [
                self.sot_id,
                lang_id,
                self.transcribe_id,
                self.notimestamps_id,
                *text_ids,
                self.eos_id
            ]
            labels_seqs.append({"input_ids": seq})

        labels_batch = tok.pad(labels_seqs, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )

        if (labels[:, 0] == self.decoder_start_token_id).all().item():
            labels = labels[:, 1:]
        batch["labels"] = labels.to(torch.long)
        return batch