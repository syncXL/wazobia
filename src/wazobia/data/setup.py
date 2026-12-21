from omegaconf import DictConfig
from datasets import interleave_datasets
from datasets.distributed import split_dataset_by_node

from . import tools, config
from .base import BaseDataset

def load_dataset_lcl(
    repo_id: str,
    data_cfg:config.SliceConfig,
    pr: list[float] | None = None,
    split_ds_by_node: bool = False,
    rank: int = 0,
    world_size: int = 1,
    seed: int = 42
):
    ds = []
    for t in data_cfg.hf_data_cfg:
        ds_slice = tools.prepare_asr_data(
            repo_id,
            t.name,
            t.streaming,
            t.split
        )
        ds_slice = ds_slice.map(lambda x, lang=t.language: {**x, "lang": lang})
        ds.append(ds_slice)
    ds = interleave_datasets(ds, pr, stopping_strategy="all_exhausted", seed=seed)

    if data_cfg.shuffle_n > 0:
        ds = ds.shuffle(seed=seed, buffer_size=data_cfg.shuffle_n)

    if split_ds_by_node:
        ds = split_dataset_by_node(ds, rank, world_size)

    ds = BaseDataset(ds, data_cfg,seed=seed)
    return ds

def setup_dataset(cfg: DictConfig, rank, world_size):
    data_dist = cfg.model.data_dist

    train_dist = tools.get_sampling_probabilites(
        data_dist,
        [c.name for c in cfg.model.train_ds.hf_data_cfg],
        cfg.model.beta_l,
        cfg.model.beta_s)

    valid_ds = cfg.model.get("valid_ds", None)
    test_ds = cfg.model.get("test_ds", None)

    train_ds = load_dataset_lcl(cfg.model.data_path, cfg.model.train_ds, train_dist, True, rank, world_size, cfg.seed)
    if (valid_ds_cfg := getattr(cfg.model, "valid_ds", None)):
        valid_ds = load_dataset_lcl(cfg.model.data_path, valid_ds_cfg)

    if (test_ds_cfg := getattr(cfg.model, "test_ds", None)):
        test_ds = load_dataset_lcl(cfg.model.data_path, test_ds_cfg)

    return  train_ds, valid_ds, test_ds