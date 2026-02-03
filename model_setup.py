from transformers import MBartForConditionalGeneration, MBart50Tokenizer
from peft import LoraConfig, get_peft_model, TaskType
import torch


def setup_model_and_tokenizer(
    model_name: str = "facebook/mbart-large-50",
    device: str = None
):
   
    # Auto-detect device if not specified
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"Loading model and tokenizer on device: {device}")
    
    # Load tokenizer
    tokenizer = MBart50Tokenizer.from_pretrained(model_name)
    print(f"Tokenizer loaded. Vocab size: {len(tokenizer)}")
    
    # Load base model
    model = MBartForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map="auto" if device == "cuda" else None
    )
    
    if device == "cpu":
        model = model.to(device)
    
    print(f"Base model loaded on {device}")
    
    # Configure LoRA
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
    )
    
    # Apply LoRA to model
    model = get_peft_model(model, lora_config)
    
    # Print parameter statistics
    model.print_trainable_parameters()
    
    return model, tokenizer


def count_parameters(model):
   
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return total_params, trainable_params


if __name__ == "__main__":
    # Test model loading
    model, tokenizer = setup_model_and_tokenizer()
    
    total_params, trainable_params = count_parameters(model)
    print(f"\nParameter Summary:")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Trainable percentage: {100 * trainable_params / total_params:.2f}%")
