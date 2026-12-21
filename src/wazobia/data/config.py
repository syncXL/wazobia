from collections.abc import Sequence, Mapping
from dataclasses import dataclass


@dataclass
class HFDataCFG:
    path: str
    name: str
    language: str
    split: str
    streaming: bool
    trust_remote_code: bool

@dataclass
class SliceConfig:
    manifest_filepath: str
    streaming: bool
    normalize_text: bool
    symbols_to_keep: Sequence[str]
    audio_key: str
    sample_rate_key: str
    text_key: str
    hf_data_cfg: Sequence[HFDataCFG]
    sample_rate: int
    batch_size: int
    shuffle: bool
    shuffle_n: int
    num_workers: int
    pin_memory: bool
    use_start_end_token: bool
    min_duration: float
    max_duration: float
    max_batch_duration: float
    max_batch_size: int
    sort_buffer_size: int
    augmentor : Mapping[str, Mapping]
    cycle: bool = True
