from torch.utils.data import IterableDataset

from .config import SliceConfig
from .tools import decode_audio_sample

from nemo.collections.asr.parts.preprocessing.perturb import process_augmentations
from nemo.collections.asr.parts.preprocessing.segment import AudioSegment

class BaseDataset(IterableDataset):
    def __init__(self, dataset, cfg: SliceConfig, *, seed: int = 42):
        super().__init__()
        self.dataset = dataset
        self.sample_rate = int(cfg.sample_rate)
        self.audio_key = cfg.audio_key
        self.text_key = cfg.text_key
        self.min_duration = float(cfg.min_duration)
        self.max_duration = float(cfg.max_duration)
        self.seed = int(seed)
        self._pass = 0
        self.cycle = bool(cfg.cycle)

        self.augmentor = None
        if getattr(cfg, "augmentor", None):
            self.augmentor = process_augmentations(cfg.augmentor)

    def _augment_wav(self, wav):
        if self.augmentor is None:
            return wav
        seg = AudioSegment(samples=wav, sample_rate=self.sample_rate)
        self.augmentor.perturb(seg)
        return seg.samples

    def __iter__(self):
        while True:
            if self._pass > 0 and hasattr(self.dataset, "set_epoch"):
                self.dataset.set_epoch(self._pass)
            self._pass += 1

            yielded_any = False
            for raw_sample in self.dataset:
                try:
                    wav, sr = decode_audio_sample(raw_sample.get("audio"), self.sample_rate)
                except Exception:
                    continue

                dur = raw_sample.get("duration_sec", None) or (len(wav) / sr)
                if dur < self.min_duration or dur > self.max_duration:
                    continue

                try:
                    wav = self._augment_wav(wav)
                except Exception:
                    continue

                yielded_any = True
                yield {
                    "audio": wav,
                    "text": raw_sample["text"],
                    "lang": raw_sample.get("lang"),
                }

            if not yielded_any or not self.cycle:
                break
