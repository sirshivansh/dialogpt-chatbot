import os
import sys
import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = os.getenv("MODEL_NAME", "microsoft/DialoGPT-small")
MAX_CONTEXT_TOKENS = int(os.getenv("MAX_CONTEXT_TOKENS", "896"))
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "128"))

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def is_colab() -> bool:
    return "COLAB_RELEASE_TAG" in os.environ or "google.colab" in sys.modules


tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(DEVICE)
model.eval()


def generate_reply(message: str, _history: list, history_ids: torch.Tensor | None):
    """Generate a reply using per-session token history (safe for multi-user demos)."""
    text = (message or "").strip()
    if not text:
        return "", history_ids

    new_input_ids = tokenizer.encode(
        text + tokenizer.eos_token,
        return_tensors="pt",
    ).to(DEVICE)

    if history_ids is not None:
        bot_input_ids = torch.cat([history_ids.to(DEVICE), new_input_ids], dim=-1)
    else:
        bot_input_ids = new_input_ids

    # Truncate older turns so long conversations never exceed the model context limit.
    if bot_input_ids.shape[-1] > MAX_CONTEXT_TOKENS:
        bot_input_ids = bot_input_ids[:, -MAX_CONTEXT_TOKENS:]

    with torch.no_grad():
        output_ids = model.generate(
            bot_input_ids,
            max_new_tokens=MAX_NEW_TOKENS,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=True,
            top_k=50,
            top_p=0.95,
            temperature=0.7,
        )

    reply_ids = output_ids[:, bot_input_ids.shape[-1] :]
    reply = tokenizer.decode(reply_ids[0], skip_special_tokens=True).strip()
    if not reply:
        reply = "I didn't quite catch that — could you rephrase?"

    # Store detached CPU tensor in per-user Gradio state.
    return reply, output_ids.detach().cpu()


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="DialoGPT Chatbot") as demo:
        state = gr.State(value=None)

        gr.Markdown(
            "# DialoGPT Chatbot\n"
            f"Interactive multi-turn chatbot powered by **`{MODEL_NAME}`** and **Gradio** (`{DEVICE.type.upper()}`).\n\n"
            "_Note: DialoGPT-small is a lightweight conversational model — replies are for demo and learning purposes._"
        )

        chatbot = gr.Chatbot(height=420, label="Conversation")
        msg = gr.Textbox(
            placeholder="Type a message and press Enter...",
            show_label=False,
            container=False,
        )
        with gr.Row():
            send_btn = gr.Button("Send", variant="primary")
            clear_btn = gr.Button("Clear Chat")

        gr.Examples(
            examples=[
                "Hey! How is your day going?",
                "What's a fun movie to watch tonight?",
                "Tell me a quick joke.",
            ],
            inputs=msg,
        )

        def on_submit(user_message, chat_history, history_ids):
            chat_history = list(chat_history or [])
            if not (user_message or "").strip():
                return "", chat_history, history_ids
            reply, new_state = generate_reply(user_message, chat_history, history_ids)
            chat_history.append((user_message, reply))
            return "", chat_history, new_state

        def on_clear():
            return "", [], None

        msg.submit(on_submit, [msg, chatbot, state], [msg, chatbot, state])
        send_btn.click(on_submit, [msg, chatbot, state], [msg, chatbot, state])
        clear_btn.click(on_clear, None, [msg, chatbot, state])

    return demo


demo = build_demo()


def launch_demo(share: bool | None = None, debug: bool | None = None):
    in_colab = is_colab()
    if share is None:
        env_share = os.getenv("GRADIO_SHARE")
        if env_share is not None:
            share = env_share.lower() in ("1", "true", "yes")
        else:
            # Automatically expose a public *.gradio.live URL when running in Google Colab.
            share = in_colab
    if debug is None:
        debug = in_colab

    demo.queue().launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.getenv("PORT", os.getenv("GRADIO_SERVER_PORT", "7860"))),
        share=share,
        debug=debug,
    )


if __name__ == "__main__":
    launch_demo()
