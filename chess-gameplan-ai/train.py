import pandas as pd
from datasets import Dataset
import torch
from unsloth import FastLanguageModel
from transformers import TrainingArguments
from trl import SFTTrainer
from peft import LoraConfig

# --- 1. LOAD AND PROCESS DATA ---

print("Loading games.csv...")
# Assumes games.csv is in the same directory
df = pd.read_csv("games.csv")

# Clean the data
df = df.dropna(subset=['moves', 'opening_ply', 'opening_name'])
df = df.reset_index(drop=True)

def get_opening_moves(row):
    try:
        ply = int(row['opening_ply'])
        opening_moves_list = row['moves'].split(' ')[:ply]
        return ' '.join(opening_moves_list)
    except:
        return None

df['opening_moves_sequence'] = df.apply(get_opening_moves, axis=1)
df = df.dropna(subset=['opening_moves_sequence'])
df = df.reset_index(drop=True)

# --- This is our "Opening Identifier" prompt template ---
prompt_template = """### Instruction:
You are a Chess Opening Identifier. Given a sequence of moves, state the official name of the opening.

### Input (The Moves):
{}

### Response (The Opening):
{}"""

def format_opening_prompt(row):
    return prompt_template.format(
        row['opening_moves_sequence'],
        row['opening_name']
    )

df['text'] = df.apply(format_opening_prompt, axis=1)
print(f"Loaded and processed {len(df)} game openings.")

final_dataset = Dataset.from_pandas(df[['text']])
print("\nDataset is now ready for training!")

# --- 2. FINE-TUNE THE MODEL ---

max_seq_length = 2048 
dtype = None 
load_in_4bit = True

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/mistral-7b-v0.3-bnb-4bit", 
    max_seq_length = max_seq_length,
    dtype = dtype,
    load_in_4bit = load_in_4bit,
)

model = FastLanguageModel.get_peft_model(
    model,
    r = 16, 
    lora_alpha = 16,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj"],
    lora_dropout = 0,
    bias = "none",
    use_gradient_checkpointing = "unsloth", 
    random_state = 3407,
)

trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = final_dataset,
    dataset_text_field = "text", 
    max_seq_length = max_seq_length,
    dataset_num_proc = 2,
    packing = False, 
    args = TrainingArguments(
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 4,
        warmup_steps = 5,
        max_steps = 200, # Increase this for a better model
        learning_rate = 2e-4,
        fp16 = not torch.cuda.is_bf16_supported(),
        bf16 = torch.cuda.is_bf16_supported(),
        logging_steps = 1,
        optim = "adamw_8bit",
        weight_decay = 0.01,
        lr_scheduler_type = "linear",
        seed = 3407,
        output_dir = "outputs", # This is where the model saves
        report_to="none",
    ),
)

print("Starting the fine-tuning process...")
trainer.train()

print("Fine-tuning complete!")
print("Model adapters saved to the 'outputs/' directory.")