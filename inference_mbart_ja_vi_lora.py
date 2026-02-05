"""
Inference script for Japanese → Vietnamese translation using
facebook/mbart-large-50 fine-tuned with LoRA (PEFT).

Python 3.12 compatible, single-GPU or CPU.
"""

import argparse
import os
from typing import Tuple

import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForSeq2SeqLM, MBart50TokenizerFast


MODEL_NAME = "facebook/mbart-large-50"
SRC_LANG = "ja_XX"
TGT_LANG = "vi_VN"


def load_model_and_tokenizer(adapter_dir: str) -> Tuple[PeftModel, MBart50TokenizerFast]:
    """
    Load the base MBART model and LoRA adapter from `adapter_dir`,
    along with the tokenizer.
    """
    if not os.path.isdir(adapter_dir):
        raise FileNotFoundError(f"Adapter directory not found: {adapter_dir}")

    # Load tokenizer (saved during training)
    tokenizer = MBart50TokenizerFast.from_pretrained(adapter_dir)

    # Load PEFT configuration to get base model name
    peft_config = PeftConfig.from_pretrained(adapter_dir)
    base_model_name_or_path = getattr(peft_config, "base_model_name_or_path", MODEL_NAME)

    # Load base model and then apply LoRA adapter
    base_model = AutoModelForSeq2SeqLM.from_pretrained(base_model_name_or_path)
    model = PeftModel.from_pretrained(base_model, adapter_dir)

    # Ensure correct forced BOS token for target language
    if hasattr(model.config, "forced_bos_token_id") and hasattr(
        tokenizer, "lang_code_to_id"
    ):
        model.config.forced_bos_token_id = tokenizer.lang_code_to_id[TGT_LANG]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    return model, tokenizer


def translate_ja_to_vi(text: str, adapter_dir: str) -> str:
    """
    Translate Japanese text to Vietnamese using a LoRA-adapted MBART model.

    Args:
        text: Input Japanese sentence.
        adapter_dir: Directory containing the saved LoRA adapter and tokenizer.

    Returns:
        Translated Vietnamese sentence.
    """
    model, tokenizer = load_model_and_tokenizer(adapter_dir)

    # Set language codes
    tokenizer.src_lang = SRC_LANG
    tokenizer.tgt_lang = TGT_LANG

    device = next(model.parameters()).device

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=256,
    ).to(device)

    with torch.no_grad():
        generated_tokens = model.generate(
            **inputs,
            num_beams=5,
            max_new_tokens=256,
        )

    decoded = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
    return decoded[0] if decoded else ""


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Japanese → Vietnamese translation using a LoRA-adapted MBART model."
    )
    parser.add_argument(
        "--adapter_dir",
        type=str,
        required=True,
        help="Path to directory containing LoRA adapter and tokenizer (training output_dir).",
    )
    parser.add_argument(
        "--text",
        type=str,
        required=True,
        help="Japanese text to translate.",
    )
    args = parser.parse_args()

    translation = translate_ja_to_vi(args.text, args.adapter_dir)
    print(translation)


if __name__ == "__main__":
    main()

