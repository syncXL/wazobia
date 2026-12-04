from pathlib import Path
import subprocess
import sys


def build_tokenizer_spe(
    transcript: str,
    save_path: str,
    vocab_size: int = 512,
    t_type: str = "spe",
    spe_type: str = "unigram",
) -> str:
    script_path = Path(__file__).resolve().parent / "scripts" / "process_asr_text_tokenizer.py"
    if not script_path.exists():
        raise FileNotFoundError(f"Tokenizer script not found: {script_path}")

    transcript_path = Path(transcript)
    if not transcript_path.exists():
        raise FileNotFoundError(f"Transcript file not found: {transcript_path}")

    out_dir = Path(save_path)
    if not out_dir.exists():
        raise FileNotFoundError(f"Save path not found: {out_dir}")

    cmd = [
        sys.executable,
        str(script_path),
        f"--data_file={transcript_path}",
        f"--data_root={out_dir}",
        f"--tokenizer={t_type}",
        f"--spe_type={spe_type}",
        "--spe_character_coverage=1.0",
        "--log",
        f"--vocab_size={vocab_size}",
    ]
    subprocess.run(cmd, check=True)
    return str(out_dir)