import random

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Iterator

import numpy as np
import torch
from nemo.collections.asr.parts.preprocessing.perturb import process_augmentations
from nemo.collections.asr.parts.preprocessing.segment import AudioSegment

from torch import Tensor
from torch.utils.data import IterableDataset, Dataset
from wazobia.parakeet.dataprep.audio import decode_audio_sample
from wazobia.parakeet.dataprep.config import SliceConfig
from wazobia.parakeet.tokenizer import TokenizerProtocol



@dataclass
class ASRBatch:
    audio_signal: Tensor
    audio_lengths: Tensor
    tokens: Tensor
    token_lengths: Tensor


def collate_asr_audio_batch(samples: list[tuple[np.ndarray, list[int]]], pad_int=0) -> ASRBatch:
    token_length = torch.tensor([len(tokens) for _, tokens in samples], dtype=torch.long)
    wav_length = torch.tensor([len(wav) for wav, _ in samples], dtype=torch.long)
    max_tok_len = int(token_length.max().item())
    max_wav_len = int(wav_length.max().item())
    batch_size = len(samples)
    audio = torch.zeros((batch_size, max_wav_len), dtype=torch.float32)
    tokens = torch.full((batch_size, max_tok_len), fill_value=pad_int, dtype=torch.long)

    for i, (wav, token) in enumerate(samples):
        wav_t = torch.as_tensor(wav, dtype=torch.float32)
        token_t = torch.as_tensor(token, dtype=torch.long)

        audio[i,: len(wav)] = wav_t
        tokens[i, : len(token)] = token_t

    return ASRBatch(
        audio_signal=audio,
        audio_lengths=wav_length,
        tokens=tokens,
        token_lengths=token_length
    )




class ASRDataset(IterableDataset):

    def __init__(
        self,
        dataset: Dataset | IterableDataset,
        tokenizer: TokenizerProtocol,
        cfg: SliceConfig,
        *,
        seed: int = 42
    ):
        super().__init__()
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.sample_rate = int(cfg.sample_rate)
        self.min_duration = float(cfg.min_duration)
        self.max_duration = float(cfg.max_duration)
        self.max_batch_duration = float(cfg.max_batch_duration)
        self.max_batch_size = int(cfg.max_batch_size)
        self.sort_buffer_size = max(1, int(cfg.sort_buffer_size))
        self.seed = int(seed)
        self._pass = 0
        self._rng = random.Random(self.seed)
        self.cycle = bool(cfg.cycle)
        self.augmentor = None
        if getattr(cfg, "augmentor", None):
            self.augmentor = process_augmentations(cfg.augmentor)



    def state_dict(self) -> dict[str, Any]:
        if hasattr(self.dataset, "state_dict"):
            return self.dataset.state_dict()
        return {}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if state_dict and hasattr(self.dataset, "load_state_dict"):
            self.dataset.load_state_dict(state_dict)

    def _emit_sorted_batches(self, buf: list[tuple[float, np.ndarray, list[int]]], pad_id: int = 0) -> Iterator[ASRBatch]:
        buf.sort(key=lambda x: x[0])
        batch: list[tuple[np.ndarray, list[int]]] = []
        max_dur_in_batch = 0.0

        for dur, wav, tokens in buf:
            cand_max = max(max_dur_in_batch, dur)
            cand_padded_dur = cand_max * (len(batch) + 1)

            if batch and (
                len(batch) >= self.max_batch_size or cand_padded_dur > self.max_batch_duration
            ):
                yield collate_asr_audio_batch(batch, pad_id)
                batch = [(wav, tokens)]
                max_dur_in_batch = dur
            else:
                batch.append((wav, tokens))
                max_dur_in_batch = cand_max
        
        if batch:
            yield collate_asr_audio_batch(batch, pad_id)

    def _augment_wav(self, wav):
        if self.augmentor is None:
            return wav

        seg = AudioSegment(samples=wav, sample_rate=self.sample_rate)
        self.augmentor.perturb(seg)
        return seg.samples

    def __iter__(self) -> Iterator[ASRBatch]:
        while True:
            if self._pass > 0 and hasattr(self.dataset, "set_epoch"):
                self.dataset.set_epoch(self._pass)
            self._pass += 1

            buf = []
            yielded_any = False

            for raw_sample in self.dataset:
                try:
                    wav, sr = decode_audio_sample(raw_sample.get("audio"), self.sample_rate)
                except Exception:
                    continue

                dur = raw_sample.get("duration_sec", None) or len(wav) / sr
                if dur < self.min_duration or dur > self.max_duration:
                    continue

                try:
                    wav = self._augment_wav(wav)
                except Exception as exc:
                    print(exc)
                    continue

                dur = len(wav) / sr

                tokens = self.tokenizer.encode(raw_sample["text"])
                buf.append((dur, wav, tokens))

                if len(buf) >= self.sort_buffer_size:
                    for batch in self._emit_sorted_batches(buf, self.tokenizer.pad_id):
                        yielded_any = True
                        yield batch
                    buf = []

            if buf:
                for batch in self._emit_sorted_batches(buf, self.tokenizer.pad_id):
                    yielded_any = True
                    yield batch

            if not yielded_any or not self.cycle:
                break


        