import evaluate
import numpy as np

from transformers import WhisperProcessor

def setup_metrics(processor: WhisperProcessor):

    metrics = evaluate.combine(["wer", "cer"],)
    def compute_metrics(pred):
        pred_ids = pred.predictions
        label_ids = pred.label_idss

        if isinstance(pred_ids, tuple):
            pred_ids = pred_ids[0]

        label_ids = np.where(
            label_ids != -100, label_ids, processor.tokenizer.pad_token_ids
        )

        pred_str = processor.tokenizer.batch_decode(
            pred_ids, skip_special_tokens=True
        )

        label_str = processor.tokenizer.batch_decode(
            label_ids, skip_special_tokens=True
        )

        pred_str = [s.strip() for s in pred_str]
        label_str = [s.strip() for s in label_str]

        filtered = [
            (p, l) for p, l in zip(pred_str, label_str) if len(l) > 0
        ]

        if not filtered:
            return {"wer" : 0.0, "cer" : 0.0}

        preds, refs = zip(*filtered)
        metrics.compute(predictions=preds, references=refs)
        return metrics

    return compute_metrics