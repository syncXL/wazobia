import torch

from collections.abc import Mapping

from omegaconf import DictConfig
from transformers import WhisperForConditionalGeneration, WhisperProcessor


def add_language_tags(
        model: WhisperForConditionalGeneration,
        processor: WhisperProcessor,
        lang_map: Mapping[str, str]):
    num_added = processor.tokenizer.add_special_tokens(
        {"additional_special_tokens" : list(lang_map.keys())}
    )
    model.resize_token_embeddings(len(processor.tokenizer))
    emb_weight = model.get_input_embeddings().weight
    with torch.no_grad():
        for new_lang, old_lang in lang_map.items():
            if old_lang is None:
                continue
            old_id = processor.tokenizer.convert_tokens_to_ids(old_lang)
            new_id = processor.tokenizer.convert_tokens_to_ids(new_lang)
            emb_weight[new_id].copy_(emb_weight[old_id])

    model.tie_weights()
    return processor ,model


def setup_processor_and_model(cfg: DictConfig):
    model_id = getattr(cfg, "model_id", "openai/whisper-small")
    processor = WhisperProcessor.from_pretrained(model_id)
    model  = WhisperForConditionalGeneration.from_pretrained(model_id)
    if (lang_map := getattr(cfg,"lang_map", None)):
        processor, model = add_language_tags(model, processor, lang_map)

    if (spec_augment := getattr(cfg, "spec_augment", None)):
        model.config.apply_spec_augment = True
        for p, value in spec_augment.items():
            if hasattr(model.config, p):
                setattr(model.config, p, value)

    model.config.use_cache = False
    return processor ,model