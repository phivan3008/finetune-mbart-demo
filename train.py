"""
Training Script for MBart50 LoRA Fine-tuning
Bidirectional Japanese ⇄ Vietnamese Translation
"""

import json
import os
import logging
from typing import Dict, List, Tuple
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import (
    MBartForConditionalGeneration,
    MBart50Tokenizer,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model, TaskType

# Language codes for MBart50
JA_XX = "ja_XX"
VI_VN = "vi_VN"


class BidirectionalTranslationDataset(Dataset):
    """
    Dataset that creates bidirectional translation pairs from JSONL data.
    Each record generates two training examples:
    1. Japanese → Vietnamese
    2. Vietnamese → Japanese
    """
    
    def __init__(
        self,
        jsonl_path: str,
        tokenizer,
        max_source_length: int = 256,
        max_target_length: int = 256,
    ):
        """
        Initialize dataset.
        
        Args:
            jsonl_path: Path to JSONL file with 'jp', 'vn', and optionally 'domain' fields
            tokenizer: MBart50Tokenizer instance
            max_source_length: Maximum source sequence length
            max_target_length: Maximum target sequence length
        """
        self.tokenizer = tokenizer
        self.max_source_length = max_source_length
        self.max_target_length = max_target_length
        
        # Load and process data
        self.examples = []
        self._load_data(jsonl_path)
        
        print(f"Loaded {len(self.examples)} training examples from {jsonl_path}")
    
    def _load_data(self, jsonl_path: str):
        """Load JSONL data and create bidirectional pairs."""
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                
                record = json.loads(line)
                jp_text = record.get("jp", "").strip()
                vn_text = record.get("vn", "").strip()
                domain = record.get("domain", "general").strip()
                
                if not jp_text or not vn_text:
                    continue
                
                # Create Japanese → Vietnamese example
                self.examples.append({
                    "source_text": f"[DOMAIN={domain}] {jp_text}",
                    "target_text": vn_text,
                    "src_lang": JA_XX,
                    "tgt_lang": VI_VN,
                })
                
                # Create Vietnamese → Japanese example
                self.examples.append({
                    "source_text": f"[DOMAIN={domain}] {vn_text}",
                    "target_text": jp_text,
                    "src_lang": VI_VN,
                    "tgt_lang": JA_XX,
                })
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        example = self.examples[idx]
        
        # Set tokenizer language codes
        self.tokenizer.src_lang = example["src_lang"]
        
        # Tokenize source
        source_encoded = self.tokenizer(
            example["source_text"],
            max_length=self.max_source_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        
        # Tokenize target
        target_encoded = self.tokenizer(
            text_target=example["target_text"],
            max_length=self.max_target_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        
        # Prepare labels (replace padding token id with -100)
        labels = target_encoded["input_ids"].squeeze(0)
        labels[labels == self.tokenizer.pad_token_id] = -100
        
        return {
            "input_ids": source_encoded["input_ids"].squeeze(0),
            "attention_mask": source_encoded["attention_mask"].squeeze(0),
            "labels": labels,
        }


def load_datasets(
    jsonl_path: str,
    tokenizer,
    train_ratio: float = 0.85,
    eval_ratio: float = 0.05,
    test_ratio: float = 0.10,
    max_source_length: int = 256,
    max_target_length: int = 256,
):
    """
    Load and split dataset into train/eval/test sets.
    
    Args:
        jsonl_path: Path to JSONL file
        tokenizer: Tokenizer instance
        train_ratio: Proportion for training set
        eval_ratio: Proportion for evaluation set
        test_ratio: Proportion for test set
        max_source_length: Maximum source sequence length
        max_target_length: Maximum target sequence length
    
    Returns:
        train_dataset, eval_dataset, test_dataset
    """
    # Load full dataset
    full_dataset = BidirectionalTranslationDataset(
        jsonl_path=jsonl_path,
        tokenizer=tokenizer,
        max_source_length=max_source_length,
        max_target_length=max_target_length,
    )
    
    # Calculate split indices
    total_size = len(full_dataset)
    train_size = int(total_size * train_ratio)
    eval_size = int(total_size * eval_ratio)
    test_size = total_size - train_size - eval_size
    
    # Split dataset
    train_dataset = torch.utils.data.Subset(full_dataset, range(0, train_size))
    eval_dataset = torch.utils.data.Subset(full_dataset, range(train_size, train_size + eval_size))
    test_dataset = torch.utils.data.Subset(full_dataset, range(train_size + eval_size, total_size))
    
    print(f"\nDataset splits:")
    print(f"  Train: {len(train_dataset)} examples")
    print(f"  Eval: {len(eval_dataset)} examples")
    print(f"  Test: {len(test_dataset)} examples")
    
    return train_dataset, eval_dataset, test_dataset


def setup_training(
    model_name: str = "facebook/mbart-large-50",
    output_dir: str = "./mbart50-lora-ja-vi",
    learning_rate: float = 1e-5,
    batch_size: int = 8,
    gradient_accumulation_steps: int = 1,
    num_epochs: int = 5,
    warmup_ratio: float = 0.1,
    max_source_length: int = 256,
    max_target_length: int = 256,
    log_file: str = "training.log",
):
    """
    Setup model, tokenizer, and training arguments.
    
    Args:
        model_name: HuggingFace model identifier
        output_dir: Directory to save checkpoints and final model
        learning_rate: Learning rate for training
        batch_size: Training batch size
        gradient_accumulation_steps: Gradient accumulation steps
        num_epochs: Number of training epochs
        warmup_ratio: Warmup ratio for learning rate scheduler
        max_source_length: Maximum source sequence length
        max_target_length: Maximum target sequence length
        log_file: Path to log file
    
    Returns:
        model, tokenizer, training_args
    """
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    logger = logging.getLogger(__name__)
    
    # Detect device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")
    
    # Load tokenizer
    logger.info(f"Loading tokenizer from {model_name}")
    tokenizer = MBart50Tokenizer.from_pretrained(model_name)
    
    # Load base model
    logger.info(f"Loading base model from {model_name}")
    model = MBartForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map="auto" if device == "cuda" else None,
    )
    
    if device == "cpu":
        model = model.to(device)
    
    # Configure LoRA
    logger.info("Configuring LoRA adapters")
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
    )
    
    # Apply LoRA
    model = get_peft_model(model, lora_config)
    
    # Print parameter statistics
    model.print_trainable_parameters()
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")
    logger.info(f"Trainable percentage: {100 * trainable_params / total_params:.4f}%")
    
    # Training arguments
    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        warmup_ratio=warmup_ratio,
        fp16=device == "cuda",
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=500,  # Evaluate every 500 steps
        save_strategy="steps",
        save_steps=500,
        save_total_limit=3,  # Keep only 3 checkpoints
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",  # Disable wandb/tensorboard
        predict_with_generate=False,
        remove_unused_columns=False,
    )
    
    return model, tokenizer, training_args, logger


def main():
    """Main training function."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Train MBart50 with LoRA for JA-VI translation")
    parser.add_argument("--data_path", type=str, required=True, help="Path to JSONL dataset")
    parser.add_argument("--output_dir", type=str, default="./mbart50-lora-ja-vi", help="Output directory")
    parser.add_argument("--model_name", type=str, default="facebook/mbart-large-50", help="Base model name")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--learning_rate", type=float, default=1e-5, help="Learning rate")
    parser.add_argument("--num_epochs", type=int, default=5, help="Number of epochs")
    parser.add_argument("--max_source_length", type=int, default=256, help="Max source length")
    parser.add_argument("--max_target_length", type=int, default=256, help="Max target length")
    parser.add_argument("--log_file", type=str, default="training.log", help="Log file path")
    
    args = parser.parse_args()
    
    # Setup training
    model, tokenizer, training_args, logger = setup_training(
        model_name=args.model_name,
        output_dir=args.output_dir,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        max_source_length=args.max_source_length,
        max_target_length=args.max_target_length,
        log_file=args.log_file,
    )
    
    # Load datasets
    logger.info(f"Loading dataset from {args.data_path}")
    train_dataset, eval_dataset, test_dataset = load_datasets(
        jsonl_path=args.data_path,
        tokenizer=tokenizer,
        max_source_length=args.max_source_length,
        max_target_length=args.max_target_length,
    )
    
    # Data collator
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
    )
    
    # Initialize trainer
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )
    
    # Train
    logger.info("Starting training...")
    train_result = trainer.train()
    
    # Save final model
    logger.info(f"Saving final model to {args.output_dir}")
    trainer.save_model()
    tokenizer.save_pretrained(args.output_dir)
    
    # Final evaluation
    logger.info("Running final evaluation...")
    eval_results = trainer.evaluate()
    logger.info(f"Final eval loss: {eval_results['eval_loss']:.4f}")
    
    logger.info("Training completed!")


if __name__ == "__main__":
    main()
