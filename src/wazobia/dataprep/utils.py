import pandas as pd

from datasets import Dataset, IterableDataset, load_dataset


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
