import gradio as gr
import torch
from unsloth import FastLanguageModel

# --- 1. Load your Unsloth model ---
# This script loads the *local* adapters from the /model folder
MODEL_NAME = "unsloth/mistral-7b-v0.3-bnb-4bit"
ADAPTER_PATH = "model/" # Path to your local adapters

max_seq_length = 2048
dtype = None
load_in_4bit = True

print("Loading base model...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = MODEL_NAME,
    max_seq_length = max_seq_length,
    dtype = dtype,
    load_in_4bit = load_in_4bit,
)

print("Loading fine-tuned adapters...")
try:
    model = FastLanguageModel.from_pretrained(
        model = model,
        model_name = ADAPTER_PATH, # Loads from your local /model folder
    )
    FastLanguageModel.for_inference(model)
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading adapters: {e}")
    print("Please make sure the 'model/' folder contains your fine-tuned model adapters.")

# --- 2. Define the prediction function ---

# This is the prompt template you trained the model on
prompt_template = """### Instruction:
You are a Chess Opening Identifier. Given a sequence of moves, state the official name of the opening.

### Input (The Moves):
{}

### Response (The Opening):
"""

def identify_opening(moves_sequence):
    
    # Format the prompt exactly as you did for training
    prompt = prompt_template.format(moves_sequence)
    
    # Tokenize and generate
    inputs = tokenizer([prompt], return_tensors = "pt").to("cuda")
    outputs = model.generate(**inputs, max_new_tokens = 50, use_cache = True)
    
    # Decode and clean up the response
    response_text = tokenizer.batch_decode(outputs)[0]
    
    try:
        # Find the text after the response tag
        clean_response = response_text.split("### Response (The Opening):")[1].strip()
        # Remove the end-of-sequence token if it appears
        clean_response = clean_response.replace(tokenizer.eos_token, "").strip()
        
        # Take only the first part before the " | " symbol
        final_answer = clean_response.split('|')[0].strip()
        
        return final_answer
        
    except (IndexError, AttributeError):
        return "Error: Model failed to generate a valid response."

# --- 3. Create the Gradio Interface ---
print("Launching Gradio app...")
iface = gr.Interface(
    fn = identify_opening,
    inputs = [
        gr.Textbox(label="Chess Moves", value="e4 e5 Nf3 Nc6"),
    ],
    outputs = gr.Textbox(label="Identified Opening", lines=2),
    title = "Chess Opening Identifier ♟️",
    description = "This model was fine-tuned with Unsloth on games.csv. Enter a move sequence (e.g., 'e4 c5') to see the opening name."
)

# --- 4. Launch the App ---
iface.launch()