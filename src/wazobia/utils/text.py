from pathlib import Path
from tqdm import tqdm

from datasets import get_dataset_config_names, load_dataset

from wazobia.settings import settings



def collate_text(save_path: str, text_key: str = "text", exclude_keys: list[str] | None = None) -> str:
    """
    Collate function for text data.

    Args:
        text_key (str): The key for the text field. Defaults to "text".
        exclude_keys (list[str], optional): List of keys to exclude from the batch. Defaults to None.
    """

    ds_repo = settings.hf_dataset_repo
    print(ds_repo)
    configs = get_dataset_config_names(ds_repo)
    if exclude_keys:
        configs = [config for config in configs if config not in exclude_keys]

    with open(Path(save_path), "w", encoding="utf-8") as f:
        for config in tqdm(configs):
            dataset = load_dataset(ds_repo, config, split="train", streaming=True)
            dataset = dataset.select_columns([text_key])
            for example in tqdm(dataset):
                text = example.get(text_key)
                if text:
                    f.write(text + "\n")
            
    return save_path