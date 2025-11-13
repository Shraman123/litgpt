# Copyright Lightning AI.
# Licensed under the Apache License 2.0, see LICENSE file.

import json
from pathlib import Path
from typing import Iterable, Iterator, Optional, Union

import torch

from litgpt.utils import fix_and_load_json


class Tokenizer:
    def __init__(self, checkpoint_dir: Union[Path, str]) -> None:
        checkpoint_dir = Path(checkpoint_dir)
        if not checkpoint_dir.exists():
            raise NotADirectoryError(f"The checkpoint directory does not exist: {str(checkpoint_dir)}")

        self.model_name = checkpoint_dir.stem
        self.use_bos = self.check_if_bos_token_used(checkpoint_dir)
        self.bos_id = None
        self.eos_id = None

        # ------------------------------
        # 1) Try tokenizer.json (HF Tokenizers)
        # ------------------------------
        if (vocabulary_path := checkpoint_dir / "tokenizer.json").is_file():
            from tokenizers import Tokenizer as HFTokenizer

            self.processor = HFTokenizer.from_file(str(vocabulary_path))
            self.backend = "huggingface"

            # load BOS/EOS from tokenizer_config.json if present
            if (special_tokens_path := checkpoint_dir / "tokenizer_config.json").is_file():
                with open(special_tokens_path, encoding="utf-8") as fp:
                    config = json.load(fp)

                bos_token = config.get("bos_token")
                eos_token = config.get("eos_token")
                if bos_token is not None and isinstance(bos_token, dict):
                    bos_token = bos_token.get("content")
                if eos_token is not None and isinstance(eos_token, dict):
                    eos_token = eos_token.get("content")
                self.bos_id = self.token_to_id(bos_token) if bos_token is not None else None
                self.eos_id = self.token_to_id(eos_token) if eos_token is not None else None

            # generation_config.json fallback
            if (special_tokens_path := checkpoint_dir / "generation_config.json").is_file():
                try:
                    with open(special_tokens_path, encoding="utf-8") as fp:
                        config = json.load(fp)
                except json.JSONDecodeError:
                    with open(special_tokens_path, encoding="utf-8") as fp:
                        json_string = fp.read()
                        config = fix_and_load_json(json_string)

                if self.bos_id is None:
                    self.bos_id = config.get("bos_token_id")
                if self.eos_id is None:
                    self.eos_id = config.get("eos_token_id")

        # ------------------------------
        # 2) Try tokenizer.model (SentencePiece)
        # ------------------------------
        elif (vocabulary_path := checkpoint_dir / "tokenizer.model").is_file():
            from sentencepiece import SentencePieceProcessor

            self.processor = SentencePieceProcessor(model_file=str(vocabulary_path))
            self.backend = "sentencepiece"
            self.bos_id = self.processor.bos_id()
            self.eos_id = self.processor.eos_id()

        # ------------------------------
        # 3) NEW: HuggingFace AutoTokenizer fallback
        # ------------------------------
        else:
            try:
                print("[litgpt] tokenizer.json/model not found — trying HuggingFace AutoTokenizer…")

                from transformers import AutoTokenizer
                hf_tok = AutoTokenizer.from_pretrained(str(checkpoint_dir))

                class HFTokenizerWrapper:
                    def __init__(self, tok):
                        self.tok = tok

                    def encode(self, text):
                        return self.tok.encode(text, add_special_tokens=False)

                    def decode(self, ids):
                        return self.tok.decode(ids, skip_special_tokens=True)

                    def get_vocab_size(self, with_added_tokens=False):
                        return len(self.tok.get_vocab())

                    def token_to_id(self, token):
                        return self.tok.convert_tokens_to_ids(token)

                self.processor = HFTokenizerWrapper(hf_tok)
                self.backend = "huggingface"

                self.bos_id = getattr(hf_tok, "bos_token_id", None)
                self.eos_id = getattr(hf_tok, "eos_token_id", None)

                print("[litgpt] HF AutoTokenizer fallback activated.")

            except Exception as e:
                raise NotImplementedError(
                    "Could not find tokenizer.json, tokenizer.model, "
                    "and HuggingFace AutoTokenizer() also failed.\n"
                    f"Original error: {e}"
                )

        # ------------------------------
        # Fix for LLaMA decoding bug
        # ------------------------------
        self.apply_decoding_fix = None
        if (config_path := checkpoint_dir / "tokenizer_config.json").is_file():
            with open(config_path, encoding="utf-8") as fp:
                self.apply_decoding_fix = "LlamaTokenizer" in json.load(fp).get("tokenizer_class", "")

    @property
    def vocab_size(self) -> int:
        if self.backend == "huggingface":
            return self.processor.get_vocab_size(with_added_tokens=False)
        if self.backend == "sentencepiece":
            return self.processor.vocab_size()
        raise RuntimeError

    def token_to_id(self, token: str) -> int:
        if self.backend == "huggingface":
            id_ = self.processor.token_to_id(token)
        elif self.backend == "sentencepiece":
            id_ = self.processor.piece_to_id(token)
        else:
            raise RuntimeError
        if id_ is None:
            raise ValueError(f"token {token!r} not found in the collection.")
        return id_

    # ------------------------------
    # BOS token usage detection
    # ------------------------------
    def check_if_bos_token_used(self, checkpoint_dir: Path) -> bool:
        if not (tokenizer_config_path := checkpoint_dir / "tokenizer_config.json").is_file():
            return False
        with open(tokenizer_config_path, encoding="utf-8") as fp:
            config = json.load(fp)

        if checkpoint_dir.stem.startswith(("Meta-Llama-3", "Llama-3")):
            return True
        if checkpoint_dir.stem.startswith("SmolLM2") and checkpoint_dir.name.endswith("Instruct"):
            return True
        if "add_bos_token" in config:
            return config["add_bos_token"]
        return config.get("tokenizer_class") == "LlamaTokenizer"

    # ------------------------------
    # Encode text → tokens
    # ------------------------------
    def encode(
        self,
        string: str,
        device: Optional[torch.device] = None,
        bos: Optional[bool] = None,
        eos: bool = False,
        max_length: int = -1,
    ) -> torch.Tensor:

        if self.backend == "huggingface":
            tokens = self.processor.encode(string)
        elif self.backend == "sentencepiece":
            tokens = self.processor.encode(string)
        else:
            raise RuntimeError(f"`{self.backend}` is not supported.")

        if tokens is None:
            raise ValueError("`self.processor` returned tokens of None value.")

        if bos or (bos is None and self.use_bos):
            if self.bos_id is None:
                raise NotImplementedError("This tokenizer does not have a defined bos token.")
            if not tokens or tokens[0] != self.bos_id:
                tokens = [self.bos_id] + tokens
        elif tokens and tokens[0] == self.bos_id:
            tokens = tokens[1:]

        if eos and (not tokens or tokens[-1] != self.eos_id):
            tokens = tokens + [self.eos_id]
        elif tokens and tokens[-1] == self.eos_id:
            tokens = tokens[:-1]

        if max_length > 0:
            tokens = tokens[:max_length]

        return torch.tensor(tokens, dtype=torch.int, device=device)

    # ------------------------------
    # Decode tokens → string
    # ------------------------------
    def decode(self, tensor: torch.Tensor) -> str:
        tokens = [tensor.item()] if tensor.ndim == 0 else tensor.tolist()
        if len(tokens) == 1 and self.apply_decoding_fix:
            dummy_token_id = 33
            dummy_token = self.processor.decode([dummy_token_id])
            if dummy_token != "\x1e":
                dummy_token_id = 165
                dummy_token = self.processor.decode([dummy_token_id])
            return self.processor.decode([dummy_token_id] + tokens)[len(dummy_token) :]
        return self.processor.decode(tokens)

    # ------------------------------
    # Streaming decode
    # ------------------------------
    def decode_stream(
        self, token_stream: Iterable[torch.Tensor], device: Optional[torch.device] = None
    ) -> Iterator[str]:

        if self.backend == "huggingface":
            try:
                for token in token_stream:
                    yield self.decode(token)
            except KeyboardInterrupt:
                return

        elif self.backend == "sentencepiece":
            so_far = torch.tensor([], dtype=torch.long, device=device)
            decoded_so_far = ""
            try:
                for token in token_stream:
                    so_far = so_far.to(device=token.device)
                    so_far = torch.cat((so_far, token.view(-1)))
                    decoded_new = self.decode(so_far)
                    yield decoded_new[len(decoded_so_far):]
                    decoded_so_far = decoded_new
            except KeyboardInterrupt:
                return

        else:
            raise NotImplementedError(self.backend)
