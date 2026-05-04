"""
Tokenizer wrapper for IceModel.

Uses HuggingFace's AutoTokenizer for compatibility with
standard tokenizer formats (GPT-OSS-20B by default).
"""

from transformers import AutoTokenizer

DEFAULT_MODEL_ID = "openai/gpt-oss-20b"


class IceTokenizer:
    """HuggingFace tokenizer wrapper for IceModel.

    Args:
        model_id (str): HuggingFace model ID or path.
            Defaults to "openai/gpt-oss-20b".

    Attributes:
        tokenizer: An instance of HuggingFace's AutoTokenizer.
    """

    def __init__(self, model_id: str = DEFAULT_MODEL_ID):
        """Initialize the tokenizer."""
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)

    @property
    def vocab_size(self) -> int:
        """Vocabulary size."""
        return self.tokenizer.vocab_size

    def encode(self, text: str) -> list[int]:
        """Encode text to token IDs."""
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode(self, token_ids: list[int]) -> str:
        """Decode token IDs to text."""
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)
