"""
Training script to fine-tune facebook/mbart-large-50 for
Japanese → Vietnamese translation using LoRA (PEFT) on a JSONL dataset.

Python 3.12 compatible, single-GPU or CPU.
Simple, config-at-top style (no argparse).
"""

import logging
import os
import sys
import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    MBart50TokenizerFast,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)


MODEL_NAME = "facebook/mbart-large-50"
SRC_LANG = "ja_XX"
TGT_LANG = "vi_VN"

# ---- Simple configuration block (edit as needed) ----
TRAIN_FILE = "./data/train_ja_vi.jsonl"  # JSONL with fields: "jp", "vn"
OUTPUT_DIR = "./mbart_ja_vi_lora"


def setup_logging(output_dir: str) -> logging.Logger:
    """Log to stdout and to training.log in output_dir."""
    os.makedirs(output_dir, exist_ok=True)
    log_file = os.path.join(output_dir, "training.log")

    logger = logging.getLogger("mbart_ja_vi_lora")
    logger.setLevel(logging.INFO)
    logger.propagate = False  # Avoid duplicate logs if root has handlers

    # Clear existing handlers if re-running in the same process
    if logger.handlers:
        logger.handlers.clear()

    file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(name)s - %(message)s"
    )
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)

    return logger


def load_jsonl_dataset(path: str, logger: logging.Logger):
    """Load JSONL file with fields 'jp' and 'vn' into a Dataset."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"JSONL dataset not found at: {path}")

    logger.info("Loading dataset from %s", path)
    dataset = load_dataset("json", data_files={"data": path})["data"]

    # Basic sanity check
    column_names = dataset.column_names
    if "jp" not in column_names or "vn" not in column_names:
        raise ValueError(
            "Dataset must contain at least 'jp' and 'vn' fields. "
            f"Found columns: {column_names}"
        )

    logger.info("Loaded %d records with columns %s", len(dataset), column_names)
    return dataset


def preprocess_datasets(raw_datasets, tokenizer, max_source_length, max_target_length, logger):
    """Tokenize datasets, use -100 for label padding tokens."""

    def preprocess_function(examples):
        # Set language codes dynamically
        tokenizer.src_lang = SRC_LANG
        tokenizer.tgt_lang = TGT_LANG

        # Source: Japanese
        model_inputs = tokenizer(
            examples["jp"],
            max_length=max_source_length,
            truncation=True,
            padding="max_length",
        )

        # Target: Vietnamese (labels) using non-deprecated text_target API
        labels = tokenizer(
            text_target=examples["vn"],
            max_length=max_target_length,
            truncation=True,
            padding="max_length",
        )

        label_ids = labels["input_ids"]
        # Replace padding token id's in labels by -100 so they are ignored in loss
        for i in range(len(label_ids)):
            label_ids[i] = [
                (token if token != tokenizer.pad_token_id else -100)
                for token in label_ids[i]
            ]
        model_inputs["labels"] = label_ids
        return model_inputs

    logger.info("Tokenizing datasets...")
    processed_datasets = raw_datasets.map(
        preprocess_function,
        batched=True,
        remove_columns=raw_datasets["train"].column_names,
    )
    logger.info("Tokenization complete.")
    return processed_datasets


def create_lora_model(base_model_name, tokenizer, logger):
    """Load base MBART and wrap it with LoRA."""
    logger.info("Loading base model: %s", base_model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(base_model_name)

    # Ensure correct forced BOS token for target language
    if hasattr(model.config, "forced_bos_token_id") and hasattr(
        tokenizer, "lang_code_to_id"
    ):
        model.config.forced_bos_token_id = tokenizer.lang_code_to_id[TGT_LANG]

    lora_config = LoraConfig(
        r=32,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.SEQ_2_SEQ_LM,
    )

    logger.info("Wrapping model with LoRA: %s", lora_config)
    model = get_peft_model(model, lora_config)

    # Print total vs trainable parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Total parameters: %d", total_params)
    logger.info("Trainable parameters (LoRA only): %d", trainable_params)
    logger.info(
        "Trainable ratio: %.6f", trainable_params / total_params if total_params else 0.0
    )

    print(f"Total parameters: {total_params}")
    print(f"Trainable parameters (LoRA only): {trainable_params}")

    return model


def main() -> None:
    logger = setup_logging(OUTPUT_DIR)
    logger.info("Training MBART Ja→Vi with LoRA")

    # Load tokenizer
    logger.info("Loading tokenizer: %s", MODEL_NAME)
    tokenizer = MBart50TokenizerFast.from_pretrained(MODEL_NAME)

    # Ensure language codes are present
    if SRC_LANG not in tokenizer.lang_code_to_id or TGT_LANG not in tokenizer.lang_code_to_id:
        raise ValueError(
            f"Tokenizer does not support required language codes: {SRC_LANG}, {TGT_LANG}"
        )

    # Load and prepare dataset
    dataset = load_jsonl_dataset(TRAIN_FILE, logger)
    logger.info("Splitting dataset: val_ratio=%.3f", 0.1)
    dataset_dict = dataset.train_test_split(test_size=0.1, seed=42)
    dataset_dict = {
        "train": dataset_dict["train"],
        "validation": dataset_dict["test"],
    }
    tokenized_datasets = preprocess_datasets(
        dataset_dict,
        tokenizer=tokenizer,
        max_source_length=256,
        max_target_length=256,
        logger=logger,
    )

    # Create LoRA model
    model = create_lora_model(MODEL_NAME, tokenizer, logger)

    # Use single-GPU if available, otherwise CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    logger.info("Using device: %s", device)

    # Data collator for seq2seq tasks
    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)

    # Training arguments for HuggingFace Trainer
    training_args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=5,
        learning_rate=1e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=1,
        warmup_ratio=0.1,
        logging_dir=os.path.join(OUTPUT_DIR, "logs"),
        logging_steps=50,
        evaluation_strategy="steps",
        eval_steps=500,
        save_steps=500,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=torch.cuda.is_available(),
        predict_with_generate=True,
        save_strategy="steps",
        report_to=["none"],  # Disable integrations like WandB by default
    )

    logger.info("Seq2SeqTrainingArguments: %s", training_args)

    # Initialize Trainer
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    # Train
    logger.info("Starting training...")
    train_result = trainer.train()
    trainer.log_metrics("train", train_result.metrics)
    trainer.save_metrics("train", train_result.metrics)
    trainer.save_state()

    # Evaluate best model
    logger.info("Evaluating best model on validation set...")
    metrics = trainer.evaluate()
    trainer.log_metrics("eval", metrics)
    trainer.save_metrics("eval", metrics)

    # Save LoRA adapter weights and tokenizer
    logger.info("Saving LoRA adapter and tokenizer to %s", OUTPUT_DIR)
    trainer.model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    logger.info("Training completed successfully.")


if __name__ == "__main__":
    main()

