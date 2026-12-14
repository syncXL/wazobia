## pass .tsv, repo_id, b_lang, b_corpus, batch size
### valid_corpus: list_corpus with lang
from collections import namedtuple
from collections.abc import Sequence, Mapping
from dataclasses import dataclass
from typing import Any

import lightning as L
from lightning.pytorch.utilities.types import TRAIN_DATALOADERS
import pandas as pd

from datasets import get_dataset_config_names, get_dataset_split_names, interleave_datasets
from datasets.distributed import split_dataset_by_node
from torch.utils.data import DataLoader
from wazobia.dataprep import utils, asr_loader, config
from wazobia.tokenizer import wrap_tokenizer, TokenizerProtocol

def filter_metrics(metrics: pd.DataFrame, cuts: list[str]) -> pd.DataFrame:
    metrics_cuts = metrics["corpus"] + "_" + metrics["language"]
    metrics_f = metrics_cuts.map(lambda c: c in cuts)
    return metrics[metrics_f]


def get_sampling_probabilites(metrics : str, cuts: list[str], b_l: float, b_c: float) -> list[float]:
        metrics_df = pd.read_csv(metrics, delimiter="\t")
        metrics_df = filter_metrics(metrics_df, cuts)
        lang_dist = utils.get_sampling_dist(metrics_df, b_l, "language")
        corpus_dist = utils.get_sampling_dist(metrics_df, b_c, "corpus")
        corpus_given_lang = {
            c : utils.get_dist_given_prior(corpus_dist[c], lang_dist)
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

class ASRDataModule(L.LightningDataModule):
    def __init__(self, 
    data_path: str,
    train: config.SliceConfig,
    pr: Sequence[float],
    tokenizer: TokenizerProtocol,
    validation: config.SliceConfig | None = None,
    test: config.SliceConfig | None = None,
    rank : int = 0,
    world_size : int = 1,
    seed: int= 42):
        self.tokenizer = tokenizer
        self.train = train
        self.validation = validation
        self.test = test
        self.repo_id = data_path
        self.pr = pr
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.save_hyperparameters(ignore=["tokenizer"])

    def setup(self, stage: str) -> None:
        if stage == "fit":
            train_data = [utils.prepare_asr_data(self.repo_id, config=t.name, stream=t.streaming, split=t.split or "train") for t in self.train.hf_data_cfg]
            train_data = interleave_datasets(train_data, probabilities=self.pr, stopping_strategy="all_exhausted")

            if self.train.shuffle_n > 0:
                train_data = train_data.shuffle(seed=self.seed, buffer_size=self.train.shuffle_n)
            
            trainer = getattr(self, "trainer", None)
            rank = trainer.global_rank if trainer is not None else self.rank
            world_size = trainer.world_size if trainer is not None else self.world_size
            train_data = split_dataset_by_node(train_data, rank=rank, world_size=world_size)

            self.train_ds = asr_loader.ASRDataset(train_data, self.tokenizer, self.train, seed=self.seed)

            if self.validation is not None and len(self.validation.hf_data_cfg) > 0:
                valid_data = [utils.prepare_asr_data(self.repo_id , v.name, v.streaming, v.split or "validation") for v in self.validation.hf_data_cfg]
                valid_data = interleave_datasets(valid_data, stopping_strategy="all_exhausted_without_replacement")
                self.valid_ds = asr_loader.ASRDataset(valid_data, self.tokenizer, self.validation, seed=self.seed)

        if stage == "test":
            if self.test is not None and len(self.test.hf_data_cfg) > 0:
                test_data = [utils.prepare_asr_data(self.repo_id , v.name, v.streaming, v.split or "test") for v in self.test.hf_data_cfg]
                test_data = interleave_datasets(test_data, stopping_strategy="all_exhausted_without_replacement")
                self.test_ds = asr_loader.ASRDataset(test_data, self.tokenizer, self.test, seed=self.seed)
        
    def train_dataloader(self) -> Any:
        return DataLoader(self.train_ds, batch_size=None, num_workers=0, pin_memory=False)

    def val_dataloader(self) -> Any:
        if self.validation is not None:
            return DataLoader(self.valid_ds, batch_size=None, num_workers=0, pin_memory=False)
        return None

    def test_dataloader(self) -> Any:
        if self.test is not None:
            return DataLoader(self.test_ds, batch_size=None, num_workers=0, pin_memory=False)
        return None
    
