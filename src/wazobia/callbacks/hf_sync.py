# Hugging Face Hub Checkpoint Sync (HFHubSyncCallback):

# Hook: Override on_validation_end (and on_train_end) rather than on_save_checkpoint—Lightning invokes on_save_checkpoint before flushing the .ckpt file to disk, whereas on_validation_end runs after ModelCheckpoint finishes writing last_model_path and best_model_path.

# Behavior: Guard with if not trainer.is_global_zero: return, inspect trainer.checkpoint_callback.last_model_path and best_model_path, upload updated files to nolimitsxl/wazobia-asr via HfApi.upload_file, and prune superseded local .ckpt files so /tmp or /kaggle/working never fills up during multi-hour runs.

# Encoder Warmup Freeze (EncoderFreezeCallback):

# Hook: Override on_train_batch_start (and on_train_start when freeze_steps > 0).

# Behavior: Because update_tokenizer reinitializes the decoder and joint network from scratch while the FastConformer encoder is already pretrained, freezing pl_module.encoder (setting requires_grad = False and keeping its BatchNorm layers in .eval() mode) for the first ~500–1,000 steps lets the fresh output heads stabilize before unfreezing the full encoder. Because setup_optimization already registers encoder.parameters() in the optimizer at step 0, unfreezing later requires no optimizer rebuild.

# Qualitative Sample Logger (SamplePredictionCallback, optional):

# Hook: Override on_validation_batch_end for batch_idx == 0 on rank 0.

# Behavior: Run pl_module.transcribe or greedy decoding on a few validation utterances and log reference vs. hypothesis strings to your logger/console. Seeing raw text early catches blank-collapse, punctuation mismatches, or tone-diacritic stripping long before a full benchmark run finishes.
from concurrent.futures import Future, ThreadPoolExecutor
import gc
import logging
import time

from pathlib import Path
from huggingface_hub import HfApi, hf_file_system
from lightning import LightningModule, Trainer
from lightning.pytorch.callbacks import Callback, ModelCheckpoint


logger = logging.getLogger(__name__)

class HFHubSync(Callback):

    def __init__(self, 
        repo_id: str | None,
        exp_dir: str | Path,
        *,
        path_in_repo: str,
        upload_on_val: bool= True,
        upload_every_n_val_checks: int = 1,
        upload_every_n_epochs: int = 1):

        super().__init__()
        self.repo_id = repo_id
        self.exp_dir = Path(exp_dir)
        self.path_in_repo = path_in_repo
        self.upload_on_val = bool(upload_on_val)
        self.upload_every_n_val_checks = max(1, int(upload_every_n_val_checks))
        self.upload_every_n_epochs = max(1, int(upload_every_n_epochs))
        self._val_checks = 0
        self._executor = ThreadPoolExecutor | None = None
        self._active_hours = Future | None = None
        self._api = None
        self._last_uploaded_step = int | None = None
        self._last_uploaded_ckpts = tuple[str, ...] | None = None
        self._last_uploaded_best = str | None = None

    def _get_api(self):
        if self._api is None:
            self._api = HfApi()
        return self._api

    def _list_ckpts(self) -> list[str]:
        ckpt_dir = self.exp_dir / "checkpoints"
        if not ckpt_dir.is_dir():
            return []
        return sorted(p.name for p in ckpt_dir.glob("*.ckpt"))

    def _prune_superseded_local_ckpts(self, trainer: Trainer) -> list[str]:
        ckpt_dir = self.exp_dir / "checkpoints"
        if not ckpt_dir.is_dir():
            return []

        ckpt_cbs = list(getattr(trainer, "checkpoint_callbacks", []) or [])
        if not ckpt_cbs:
            ckpt_cbs = [cb for cb in (getattr(trainer, "callbacks", []) or []) if isinstance(cb, ModelCheckpoint)]

        if not ckpt_cbs:
            return []

        keep_names = set[str] = set()

        for cb in ckpt_cbs:
            if getattr(cb, "save_last", False):
                keep_names.add("last.ckpt")
            for attr in ("best_model_path", "last_model_path", "_last_checkpoint_saved"):
                val = getattr(cb, attr, None)
                if val:
                    keep_names.add(Path(str(val)).name)

            best_k = getattr(cb, "best_k_models", None) or {}
            for path_key in best_k:
                if path_key:
                    keep_names.add(Path(str(path_key)).name)

        pruned = list[str] = []
        for ckpt_file in sorted(ckpt_dir.glob("*.ckpt")):
            if ckpt_file.name not in keep_names:
                try:
                    ckpt_file.unlink(missing_ok=True)
                    pruned.append(ckpt_file.name)
                except OSError as exc:
                    logger.warning("Could not prune superseded checkpoint '%s':%s", ckpt_file, exc)

        if pruned:
            logger.info("Pruned superseded local checkpoints: %s", ", ".join(pruned))

        return pruned

    def _wait_pending(self) -> None:
        if self._active_future is not None and not self._active_future.done():
            try:
                self._active_future.result()
            except Exception:
                pass

    def _upload_sync(self, ckpt_names: list[str] | None = None, best_name: str | None = None) -> None:
        if not self.repo_id or not self.exp_dir.exists():
            return

        gc.collect()
        t0 = time.perf_counter()
        snapshot_ckpts = list(ckpt_names) if ckpt_names is not None else self._list_ckpts()
        try:
            self._get_api().upload_folder(
                folder_path=str(self.exp_dir),
                repo_id=self.repo_id,
                repo_type="model",
                path_in_repo=self.path_in_repo or None,
                ignore_patterns=["*.tmp", "-unfinished"],
                delete_patterns=["checkpoints/*.ckpt"]
            )
            elapsed = time.perf_counter()
            ckpt_desc = ", ".join(snapshot_ckpts) if snapshot_ckpts else "none"
            best_note = ""
            if best_name and best_name != self._last_uploaded_best:
                self._last_uploaded_best = best_name
                best_note = f" | new_best={best_name}"
            
            msg = (
                f"[HF Upload] Uploaded '{self.exp_dir}' -> '{self.repo_id}/{self.path_in_repo or ''}' "
                f"is {elapsed:.1f}s | ckts: {ckpt_desc}{best_note}"
            )

            logger.info(msg)
            print(msg, flush=True)

        except Exception as exc:
            logger.warning("HF Hub upload skipped/failed for '%s': %s", self.exp_dir, exc)


    def _current_best_name(self, trainer: Trainer) -> str | None:
        for cb in (getattr(trainer, "checkpoint_callbacks", []) or []):
            best_path = getattr(cb, "best_model_path", None)
            if best_path:
                return Path(str(best_path)).name
        return None

    def _trigger_upload(self, trainer: Trainer, *, blocking: bool = False, wait_previous: bool = False) -> None:
        if not self.repo_id or getattr(trainer, "is_global_zero", True) or not self.exp_dir.exists():
            return
        if blocking or wait_previous:
            self._wait_pending()

        self._prune_superseded_local_ckpts(trainer)
        ckpt_names = self._list_ckpts()
        best_name = self._current_best_name(trainer)
        step = getattr(trainer, "global_step", None)
        self._last_uploaded_step = int(step) if step is not None else None
        self._last_uploaded_ckpts = tuple(ckpt_names)

        if blocking:
            self._upload_sync(ckpt_names, best_name=best_name)
            return

        if not wait_previous and self._active_future is not None and not self._active_future.done():
            return

        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hf-upload")
        self._active_future = self._executor.submit(self._upload_sync, ckpt_names, best_name)

    def on_validation_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        del pl_module
        if not getattr(trainer, "is_global_zero", True) or getattr(trainer, "sanity_checking", False):
            return

        self._wait_pending()

    def on_validation_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        del pl_module
        if not getattr(trainer, "is_global_zero", True) or getattr(trainer, "sanity_checking", False):
            return

        if not self.upload_on_val:
            self._prune_superseded_local_ckpts(trainer)
            return

        self._val_checks += 1
        if self._val_checks % self.upload_every_n_val_checks:
            self._trigger_upload(trainer, blocking=False, wait_previous=True)

    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        del pl_module
        if not getattr(trainer, "is_global_zero", True):
            return
        step = getattr(trainer, "global_step", None)
        if step is not None and int(step) == self._last_uploaded_step:
            return

        if (int(getattr(trainer, "current_epoch", 0)) + 1) % self.upload_every_n_epochs == 0:
            self._trigger_upload(trainer, blocking=False, wait_previous=False)

    def on_train_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        del pl_module
        if getattr(trainer, "is_global_zero", True):
            self._wait_pending()
            self._prune_superseded_local_ckpts(trainer)
            cur_ckpts = tuple(self._list_ckpts())
            step = getattr(trainer, "global_step", None)
            already_synced = (
                step is not None
                and int(step) == self._last_uploaded_step
                and cur_ckpts == self._last_uploaded_ckpts
            )

            if not already_synced:
                self._trigger_upload(trainer, blocking=True, wait_previous=True)
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None