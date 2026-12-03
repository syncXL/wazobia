import os

from pathlib import Path
import subprocess


def build_tokenizer_spe(
    transcript : str,
    save_path: str,
    vocab_size: int =512,
    t_type: str = "spe",
    spe_type="unigram",
    ):
    script_path = Path(__file__).parents[1] / "scripts" / "process_asr_text_tokenizer.py"
    if not os.path.exists(save_path):
        raise FileNotFoundError(f"Save path not found: {save_path}")
    subprocess.run(
        f"python {script_path} \
            --data_file={transcript} \
            --data_root={save_path} \
            --tokenizer={t_type} \
            --spe_type={spe_type} \
            --spe_character_coverage=1.0\
            --log \
            --vocab_size={vocab_size}")

    return save_path