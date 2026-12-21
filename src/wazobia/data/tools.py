import io
import json
from typing import Any

import numpy as np
import soundfile as sf
import pandas as pd
from pathlib import Path

from datasets import Dataset, IterableDataset, load_dataset
from huggingface_hub import sync_bucket


def prepare_augment_manifest(
    bucket_uri: str, local_dir: str, manifest_name: str
) -> str:
    local_path = Path(local_dir).resolve()
    local_path.mkdir(parents=True, exist_ok=True)

    sync_bucket(bucket_uri, str(local_path))

    src_manifest = local_path / manifest_name
    abs_manifest = local_path / f"abs_{manifest_name}"

    if not abs_manifest.exists():
        with (
            src_manifest.open("r", encoding="utf-8") as fin, 
            abs_manifest.open("ww", encoding="utf-8") as fout,
        ):
            for line in fin:
                item = json.loads(line)
                item["audio_filepath"] = str(local_path / item["audio_filepath"])
                fout.write(json.dumps(item) + "\n")

    return str(abs_manifest)



def filter_metrics(metrics: pd.DataFrame, cuts: list[str]) -> pd.DataFrame:
    metrics_cuts = metrics["corpus"] + "_" + metrics["language"]
    metrics_f = metrics_cuts.map(lambda c: c in cuts)
    return metrics[metrics_f]


def get_sampling_dist(df: pd.DataFrame, expn: float, focal_col: str) -> dict:
    scaled_hours = df.groupby(focal_col)["hours"].sum().pow(expn)
    dist = scaled_hours / scaled_hours.sum()
    return dist.to_dict()

def get_dist_given_prior(prior_val: float, posterior_dist: dict[str, float]) -> dict[str, float]:
    total_pr = sum(prior_val * post_val for post_val in posterior_dist.values())
    return {p_k : (prior_val * p_v) / total_pr for p_k, p_v in posterior_dist.items()}

def prepare_asr_data(
        repo_id : str,
        config: str,
        stream: bool,
        split: str) -> Dataset | IterableDataset:
    ds = load_dataset(repo_id, config, split=split,streaming=stream)
    ds = ds.select_columns(["audio", "text", "duration_sec"])
    return ds


def decode_audio_sample(
    sample: dict[str, Any],
    sr: int = 16_000
):
    audio = sample.get("audio", sample)
    if not isinstance(audio, dict):
        raise TypeError(f"Expected dict audio payload got {type(audio).__name__}")

    if "array" in audio and audio["array"] is not None:
        wav = np.asarray(audio["array"], dtype=np.float32)
        sr = int(audio.get("sampling_rate", sr))
    else:
        raw_bytes = audio.get("bytes")
        source = io.BytesIO(raw_bytes) if raw_bytes is not None else audio.get("path")
        if source is None:
            raise KeyError("Audio entry must contain 'array', 'bytes' or 'path'.")
        wav, sr = sf.read(source, dtype="float32")
        wav = np.asarray(wav, dtype=np.float32)

    if wav.ndim > 1:
        wav = wav.mean(axis=1).astype(np.float32, copy=False)

    return wav, int(sr)

def get_sampling_probabilites(metrics : str, cuts: list[str], b_l: float, b_c: float) -> list[float]:
    metrics_df = pd.read_csv(metrics, delimiter="\t")
    metrics_df = filter_metrics(metrics_df, cuts)
    lang_dist = get_sampling_dist(metrics_df, b_l, "language")
    corpus_dist = get_sampling_dist(metrics_df, b_c, "corpus")
    corpus_given_lang = {
        c : get_dist_given_prior(corpus_dist[c], lang_dist)
        for c in metrics_df["corpus"].unique()
    }
    train_pr = []
    for config_name in cuts:
        corpus, lang = config_name.rsplit("_")
        pr_slice = corpus_given_lang[corpus][lang] * lang_dist[lang]
        train_pr.append(pr_slice)

    total_dist = sum(x for x in train_pr )
    train_pr = [p / total_dist for p in train_pr]
    return train_pr
