from pathlib import Path
import subprocess
import sys
from typing import Any, Protocol, runtime_checkable

from transformers import AutoTokenizer
from nemo.collections.common.tokenizers import SentencePieceTokenizer

@runtime_checkable
class TokenizerProtocol(Protocol):

    @property
    def pad_id(self) -> int: ...

    @property
    def vocab_size(self) -> int: ...

    def encode(self, text: str) -> list[int]: ...

    def decode(self, tokens: list[int]) -> str: ...


class NemoTokenizer:
    def __init__(self, tokenizer_or_path: Any) -> None:
        if isinstance(tokenizer_or_path, str):
            self.tokenizer = SentencePieceTokenizer(model_path=tokenizer_or_path)
        else:
            self.tokenizer = tokenizer_or_path
    
    @property
    def pad_id(self) -> int:
        tok_pad = getattr(self.tokenizer, "pad_id", -1)
        return tok_pad if tok_pad is not None and tok_pad >= 0 else 0

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.vocab_size

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.text_to_ids(text)
    
    def decode(self, tokens: list[int]) -> str:
        return self.tokenizer.ids_to_text(tokens)

class HFTokenizer:
    def __init__(self, tokenizer_or_id: Any) -> None:

        if isinstance(tokenizer_or_id, str):
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_or_id)
        else:
            self.tokenizer = tokenizer_or_id

    @property
    def pad_id(self) -> int:
        return self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0

    @property
    def vocab_size(self) -> int:
        return len(self.tokenizer)

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode(self, tokens: list[int]) -> str:
        return self.tokenizer.decode(tokens, skip_special_tokens=True)

def wrap_tokenizer(tokenizer: Any) -> TokenizerProtocol:
    """Normalize any supported tokenizer object or path into TokenizerProtocol."""
    if isinstance(tokenizer, TokenizerProtocol):
        return tokenizer

    # Detect backend by module name without requiring all backends to be installed
    cls_module = type(tokenizer).__module__
    if cls_module.startswith("nemo."):
        return NemoTokenizer(tokenizer)
    if cls_module.startswith("transformers."):
        return HFTokenizer(tokenizer)

    if isinstance(tokenizer, str):
        return NemoTokenizer(tokenizer) if tokenizer.endswith(".model") else HFTokenizer(tokenizer)

    raise TypeError(f"Unsupported tokenizer type: {type(tokenizer)!r}")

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