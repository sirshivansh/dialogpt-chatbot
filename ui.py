import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-small")
model = AutoModelForCausalLM.from_pretrained("microsoft/DialoGPT-small")

# Store chat history
chat_history_ids = None

def respond(message, history):
    global chat_history_ids

    # Encode user message
    new_input_ids = tokenizer.encode(message + tokenizer.eos_token, return_tensors='pt')

    # Concatenate new user input with chat history (if it exists)
    bot_input_ids = torch.cat([chat_history_ids, new_input_ids], dim=-1) if chat_history_ids is not None else new_input_ids

    # Generate a response
    chat_history_ids = model.generate(
        bot_input_ids,
        max_length=1000,
        pad_token_id=tokenizer.eos_token_id,
        do_sample=True,
        top_p=0.95,
        top_k=60
    )

    # Decode and return response
    response = tokenizer.decode(chat_history_ids[:, bot_input_ids.shape[-1]:][0], skip_special_tokens=True)
    return response

# Launch with new ChatInterface format
gr.ChatInterface(
    fn=respond,
    title="DialoGPT Chatbot",
    chatbot=gr.Chatbot(),
).launch(share=True)
