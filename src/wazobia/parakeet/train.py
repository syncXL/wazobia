import json
import copy
import time
from pathlib import Path
from typing import Union

import lightning.pytorch as pl
from omegaconf import DictConfig, OmegaConf, open_dict

from huggingface_hub import sync_bucket
from nemo.collections.asr.models import ASRModel
from nemo.collections.asr.losses.rnnt import RNNTLoss
from nemo.core.config import hydra_runner
from nemo.utils import logging, model_utils
from nemo.utils.exp_manager import exp_manager
from nemo.utils.get_rank import is_global_rank_zero
from nemo.utils.trainer_utils import resolve_trainer_cfg

from wazobia.parakeet.dataprep import module as dm_
from wazobia.parakeet.tokenizer import NemoTokenizer, TokenizerProtocol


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


def get_base_model(trainer: pl.Trainer, cfg: DictConfig) -> ASRModel:
    """
     Returns the base model to be fine-tuned.
    Currently supports two types of initializations:
    1) `init_from_nemo_model`, and
    2) `init_from_pretrained_model`.
    Args:
        trainer: PyTorch Lightning Trainer
        cfg: config
    Returns:
        asr_model: ASRModel instance
    """
    asr_model = None
    nemo_model_path = cfg.get("init_from_nemo_model", None)
    pretrained_name = cfg.get('init_from_pretrained_model', None)

    if nemo_model_path is not None and pretrained_name is not None:
        raise ValueError("Only pass `init_from_nemo_model` or `init_from_pretrained_model` but not both")
    elif nemo_model_path is None and pretrained_name is None:
        raise ValueError(
              "Both `init_from_nemo_model` and `init_from_pretrained_model cannot be None, should pass atleast one of them"
        )

    elif nemo_model_path is not None:
        asr_model = ASRModel.restore_from(restore_path=nemo_model_path)
    elif pretrained_name is not None:
        num_ranks = trainer.num_devices * trainer.num_devices

        if num_ranks > 1 and is_global_rank_zero():
            asr_model = ASRModel.from_pretrained(model_name=pretrained_name)
        else:
            wait_time = int(cfg.get("exp_manager", {})).get('seconds_to_sleep', 60)
            if wait_time < 60:
                wait_time = 60

            logging.info(f"Sleeping for at least {wait_time} seconds to wait for model download to finish.")

            time.sleep(wait_time)

            asr_model = ASRModel.from_pretrained(model_name=pretrained_name)
    asr_model.set_trainer(trainer)
    return asr_model

def update_tokenizer(asr_model: ASRModel, tokenizer_dir: Union[str, DictConfig], tokenizer_type: str) -> ASRModel:
    vocab_size = asr_model.tokenizer.vocab_size
    decoder = asr_model.decoder.state_dict()
    if hasattr(asr_model, 'joint'):
        joint_state = asr_model.joint.state_dict()
    else:
        joint_state = None

    if tokenizer_dir is None:
        raise ValueError("dir must be specified if update_tokenizer is True")

    logging.info("Using the tokenizer provided through config")
    asr_model.change_vocabulary(new_tokenizer_dir=tokenizer_dir, new_tokenizer_type=tokenizer_type)
    if asr_model.tokenizer.vocab_size != vocab_size:
         logging.warning(
            "The vocabulary size of the new tokenizer differs from that of the loaded model. As a result, finetuning will proceed with the new vocabulary, and the decoder will be reinitialized."
        )
    else:
        asr_model.decoder.load_state_dict(decoder)
        if joint_state is not None:
            asr_model.joint.load_state_dict(joint_state)
    return asr_model

def setup_tokenizer(tokenizer_dir: Union[str, DictConfig]) -> TokenizerProtocol:
    tokenizer = NemoTokenizer(tokenizer_dir)
    return tokenizer

def setup_datamodule(tokenizer: TokenizerProtocol, cfg: DictConfig) -> pl.LightningDataModule:
    data_dist = cfg.model.data_dist
    train_dist = dm_.get_sampling_probabilites(data_dist, [c.name for c in cfg.model.train_ds.hf_data_cfg], cfg.model.beta_l, cfg.model.beta_s)

    valid_ds = cfg.model.get("valid_ds", None)
    test_ds = cfg.model.get("test_ds", None)

    return dm_.ASRDataModule(cfg.model.data_path, cfg.model.train_ds, train_dist, tokenizer, valid_ds, test_ds)

def set_joint_fused_batch_size(asr_model, fused_batch_size: int = 1) -> None:
    bs = int(fused_batch_size)
    for target in (
        getattr(asr_model.cfg, "joint", None),
        getattr(getattr(asr_model, "joint", None), "_cfg", None),
        getattr(asr_model.cfg, "decoding", None),
    ):
        if target is None:
            continue
        with open_dict(target):
            target.fused_batch_size=bs

    joint = getattr(asr_model, "joint", None)
    if joint is not None:
        if hasattr(joint, "set_fused_batch_size"):
            joint.set_fused_batch_size(bs)
        try:
            joint.fused_batch_size = bs
        except AttributeError:
            pass

def restore_tdt_loss(asr_model: ASRModel):
    """Restore TDT loss, decoding strategy, and fused joint bindings after `change_vocabulary()`.

    NeMo's `EncDecRNNTBPEModel.change_vocabulary()` resets `asr_model.loss` to default
    plain RNN-T loss with `num_classes = num_classes_with_blank - 1` (ignoring `loss_name="tdt"`
    and `num_extra_outputs`). Rebuilding `RNNTLoss` from `asr_model.cfg.loss` and re-wiring
    `joint.set_loss` / `joint.set_wer` prevents silent non-TDT training and wrong blank indices.
    """
    loss_name, loss_kwargs = asr_model.extract_rnnt_loss_cfg(asr_model.cfg.get("loss", None))
    durations = list(loss_kwargs["durations"] if loss_kwargs and "durations" in loss_kwargs else [])
    num_classes = int(asr_model.joint.num_classes_with_blank) - 1
    if loss_name == "tdt":
        num_classes -= int(asr_model.joint.num_extra_outputs)

    asr_model.loss = RNNTLoss(
        num_classes=num_classes,
        loss_name=loss_name,
        loss_kwargs=copy.deepcopy(loss_kwargs) if loss_kwargs is not None else None,
        reduction=asr_model.cfg.get("rnnt_reduction", "mean_batch")
    )

    asr_model.change_decoding_strategy(copy.deepcopy(asr_model.cfg.decoding), verbose=False)
    set_joint_fused_batch_size(asr_model, 1)

    if getattr(asr_model.joint,  "fuse_loss_wer", False):
        asr_model.joint.set_loss(asr_model.loss)
        asr_model.joint.set_wer(asr_model.wer)

    if loss_name == "tdt":
        vocab_size = int(asr_model.tokenizer.vocab_size)
        assert num_classes == vocab_size, (
            f"TDT num_classes mismatch after change_vocabulary(): "
            f"expected vocab_size={vocab_size}, got num_classes={num_classes}"
        )
        num_extra = int(asr_model.joint.num_extra_outputs)
        assert num_extra == len(durations), (
            f"TDT num_extra_outputs mismatch: joint has {num_extra}, "
            f"loss_kwargs['durations'] has {len(durations)} ({durations})"
        )
        loss_impl_name = type(asr_model.loss._loss).__name__
        assert "tdt" in loss_impl_name.lower(), (
            f"Expected TDT loss implementation after restore, got '{loss_impl_name}'"
        )
        logging.info(
            f"TDT loss restored: num_classes={num_classes}, "
            f"num_extra_outputs={num_extra}, durations={durations}"
        )

def check_vocabulary(asr_model: ASRModel, cfg: DictConfig) -> tuple[ASRModel, TokenizerProtocol]:
    tokenizer = None
    if hasattr(cfg.model.tokenizer, 'update_tokenizer') and cfg.model.tokenizer.update_tokenizer:
        if hasattr(cfg.model.char_labels, 'update_labels') and cfg.model.char_labels.update_labels:
            raise ValueError(
                 "Both `model.tokenizer.update_tokenizer` and `model.char_labels.update_labels` cannot be passed together"
            )
        else:
            asr_model = update_tokenizer(asr_model, cfg.model.tokenizer.dir, cfg.model.tokenizer.type)
            restore_tdt_loss(asr_model)

    elif hasattr(cfg.model, 'char_labels') and cfg.model.char_labels.update_labels:
        asr_model.change_vocabulary(new_vocabulary=cfg.model.char_labels.labels)
        logging.warning("The vocabulary of the model has been updated with provided char labels.")
    else:
        logging.info("Reusing the vocabulary from the pre-trained model.")
    return asr_model, setup_tokenizer(cfg.model.tokenizer.dir)

def setup_dataloader(asr_model: ASRModel, cfg: DictConfig) -> ASRModel:
    cfg = model_utils.convert_model_config_to_dict_config(cfg)
    asr_model.setup_training_data(cfg.model.train_ds)
    asr_model.setup_validation_data(cfg.model.validation_ds)
    if hasattr(cfg.model, 'test_ds') and cfg.model.test_ds.manifest_filepath is not None:
        asr_model.setup_multiple_test_data(cfg.model.test_ds)

    return asr_model

def main(cfg):
    logging.info(f"Hydra config: {OmegaConf.to_yaml(cfg)}")

    trainer = pl.Trainer(**resolve_trainer_cfg(cfg.trainer))
    exp_manager(trainer, cfg.get("exp_manager", None))

    if hasattr(cfg, 'init_from_ptl_ckpt') and cfg.init_from_ptl_ckpt is not None:
        raise NotImplementedError(
            "Currently for simplicity of single script for all model types, we only support `init_from_nemo_model` and `init_from_pretrained_model`"
        )

    asr_model = get_base_model(trainer, cfg)

    asr_model , tokenizer = check_vocabulary(asr_model, cfg)

    datamodule = setup_datamodule(tokenizer, cfg)

    asr_model.setup_optimization(cfg.model.optim)

    if hasattr(cfg.model, 'spec_augment') and cfg.model.spec_augment is not None:
        asr_model.spec_augment = ASRModel.from_config_dict(cfg.model.spec_augment)

    trainer.fit(asr_model, datamodule=datamodule)

## Tokenizer Training:
    # - Let's follow what Parakeet did
    # The trained by also balancing their language ds
    # then they trained based on tokens and calculated their compression rate
## Data Collation - Done 

## Data AUgmentation
## Model Preparation


## Loss and Lr sched and optimizer
## Fine tune techniques they used

## Callbacks
# HF Upload
#