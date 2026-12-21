import os
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import gc
from pathlib import Path

import datasets
import fire
import polars as pl
import pyarrow as pa
import ray

from wazobia import settings
from wazobia.parakeet.file_manager import manager
from wazobia.workflows.dataprep import (
    metrics,
    utils,
)
from wazobia.workflows.dataprep.corpora import base
from wazobia.workflows.dataprep.corpora import config as corpus_config


class DataPrepCLI:

    def __init__(self) -> None:
        self.settings = settings.settings
        self.storage = manager.HFDatasetRepo(self.settings.hf_dataset_repo, self.settings.hf_token)

    @staticmethod
    def _load_configs(config_name: str) -> corpus_config.Corpora:
        config_name = config_name.removesuffix(".yaml")
        if not config_name.replace("_", "").replace("-", "").isalnum():
            raise ValueError(f"Invalid config name: {config_name!r}")
        config_path = Path(__file__).parent / "corpora/config" / f"{config_name}.yaml"
        if not config_path.is_file():
            raise FileNotFoundError(f"Corpus config not found: {config_path}")
        return utils.load_yaml(config_path, corpus_config.Corpora)

    @staticmethod
    def _resolve_accumulator(output_dir: str, accumulator: metrics.MetricsAccumulator | None) -> metrics.MetricsAccumulator:
        if accumulator is not None:
            return accumulator
        return metrics.MetricsAccumulator(str(Path(output_dir) / "metrics" / "metrics.pkl"))

    @staticmethod
    def check_versions():
        """Check and display versions of critical packages used in data preparation.

        This helps ensure compatibility and reproducibility of the data preparation pipeline.
        """
        print("📦 Package Versions:")
        print(f"  datasets: {datasets.__version__}")
        print(f"  pyarrow:  {pa.__version__}")
        print(f"  ray:      {ray.__version__}")
        print(f"  polars:   {pl.__version__}")

        # Check for known compatibility issues
        if hasattr(datasets, "__version__"):
            datasets_ver = tuple(map(int, datasets.__version__.split(".")))
            if datasets_ver >= (3, 6, 0):
                print(
                    "⚠️  Warning: datasets version >= 3.6.0 may have compatibility issues"
                )

        if hasattr(ray, "__version__"):
            ray_ver = tuple(
                map(int, ray.__version__.split(".")[:2])
            )  # Major.minor only
            if ray_ver < (2, 49):
                print("⚠️  Warning: ray version < 2.49 may have performance issues")

    def _run_pipeline(
        self,
        output_dir: str,
        load_from_hf: bool = False,
        config_name: str = "corpora",
        max_duration_s: float | None = None,
        max_samples: int | None = None,
        generate_eval_yaml: bool = False,
        name: str = "Wazobia ASR Leaderboard",
        description: str = "Evaluates ASR models across diverse African speech benchmarks.",
        evaluation_framework: str = "wazobia-bench",
    ) -> None:
        self.configs = self._load_configs(config_name)
        out_root = Path(output_dir)
        metrics_pkl = out_root / "metrics" / "metrics.pkl"
        if load_from_hf:
            self.storage.download(str(out_root / "ledger"), "ledger")
            self.storage.download(str(metrics_pkl), "metrics/metrics.pkl")
        accumulator = metrics.MetricsAccumulator(str(metrics_pkl))
        corpiler = base.CorpusCompiler()
        for cname, cconfig in self.configs.corpora.items():
            print(f"Processing {cname}")
            corpus_storage = (
                manager.HFDatasetRepo(cconfig.output_repo_id, self.settings.hf_token)
                if cconfig.output_repo_id
                else self.storage
            )
            corpiler(
                output_dir,
                accumulator,
                cconfig,
                corpus_storage,
                max_duration_s=max_duration_s,
                max_samples=max_samples,
            )
            gc.collect()
            print(f"{cname} completed")
        metrics_dir = out_root / "metrics"
        metrics_dir.mkdir(parents=True, exist_ok=True)
        tsv_path = metrics_dir / "metrics.tsv"
        accumulator.write_tsv(str(tsv_path))
        accumulator.save()
        failed = self.storage.upload([accumulator.state_path, tsv_path], local_dir=output_dir)
        if failed:
            raise ValueError(f"Failed to upload final metrics {failed}")
        readme_path = out_root / "README.md"
        readme_path.write_text(base.build_dataset_readme(self.configs), encoding="utf-8")
        failed = self.storage.upload([readme_path], local_dir=output_dir)
        if failed:
            raise ValueError(f"Failed to upload dataset README {failed}")
        if generate_eval_yaml:
            eval_path = out_root / "eval.yaml"
            eval_path.write_text(
                base.build_eval_yaml(
                    self.configs,
                    name=name,
                    description=description,
                    evaluation_framework=evaluation_framework,
                ),
                encoding="utf-8",
            )
            failed = self.storage.upload([eval_path], local_dir=output_dir)
            if failed:
                raise ValueError(f"Failed to upload eval.yaml {failed}")

    def run_full(self, output_dir: str, load_from_hf: bool = False, config_name: str = "corpora"):
        self._run_pipeline(output_dir, load_from_hf=load_from_hf, config_name=config_name)

    def run_leaderboard(
        self,
        output_dir: str,
        load_from_hf: bool = False,
        max_duration_s: float = 18_000,
        max_samples: int = 15_000,
        config_name: str = "benchmark",
        name: str = "Wazobia ASR Leaderboard",
        description: str = "Evaluates ASR models across diverse African speech benchmarks.",
        evaluation_framework: str = "wazobia-bench",
    ):
        self._run_pipeline(
            output_dir,
            load_from_hf=load_from_hf,
            config_name=config_name,
            max_duration_s=max_duration_s,
            max_samples=max_samples,
            generate_eval_yaml=True,
            name=name,
            description=description,
            evaluation_framework=evaluation_framework,
        )

    def generate_eval_yaml(
        self,
        output_dir: str,
        config_name: str = "benchmark",
        name: str = "Wazobia ASR Leaderboard",
        description: str = "Evaluates ASR models across diverse African speech benchmarks.",
        evaluation_framework: str = "wazobia-bench",
        upload: bool = True,
    ) -> Path:
        """Generate eval.yaml from a corpus config and optionally upload it to Hugging Face."""
        configs = self._load_configs(config_name)
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        eval_path = out_root / "eval.yaml"
        eval_path.write_text(
            base.build_eval_yaml(
                configs,
                name=name,
                description=description,
                evaluation_framework=evaluation_framework,
            ),
            encoding="utf-8",
        )
        if upload:
            failed = self.storage.upload([eval_path], local_dir=output_dir)
            if failed:
                raise ValueError(f"Failed to upload eval.yaml {failed}")
        return eval_path


if __name__ == "__main__":
    if not ray.is_initialized():
        kaggle_working = Path("/kaggle/working")
        if os.environ.get("RAY_TMPDIR"):
            ray_temp_dir = Path(os.environ["RAY_TMPDIR"])
        elif kaggle_working.is_dir():
            ray_temp_dir = kaggle_working / "ray"
        else:
            ray_temp_dir = Path.home() / ".cache" / "wazobia" / "ray"
        Path(ray_temp_dir).mkdir(parents=True, exist_ok=True)
        ray.init(
            _temp_dir=str(ray_temp_dir),
            runtime_env={
                "working_dir": str(Path.cwd()),
                "excludes": [".venv", "data", "notebooks", ".env", "bucket", "ledger", "metrics", "staging"],
                "env_vars": {"HF_HUB_DISABLE_XET": "1"},
            },
        )

    ctx = ray.data.DataContext.get_current()
    ctx.enable_rich_progress_bars = True
    ctx.use_ray_tqdm = False
    ctx.target_max_block_size = 64 * 1024 * 1024

    try:
        fire.Fire(DataPrepCLI)
    finally:
        if ray.is_initialized():
            ray.shutdown()
