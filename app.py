import os
import sys
import gradio as gr
from llm_client import DEFAULT_MODELS, chat_completion, get_default_provider

SYSTEM_PRESETS = {
    "General Assistant": "You are a helpful, clear, and accurate AI assistant.",
    "Coding Tutor": "You are a patient senior software engineer. Explain concepts clearly with minimal, runnable examples.",
    "Concise Explainer": "Give crisp, structured, direct answers. Use short bullet points when helpful.",
}


def is_colab() -> bool:
    return "COLAB_RELEASE_TAG" in os.environ or "google.colab" in sys.modules


def _build_env_status() -> str:
    found = []
    if os.getenv("GROQ_API_KEY"):
        found.append("Groq")
    if os.getenv("GEMINI_API_KEY"):
        found.append("Gemini")
    if found:
        return f"Server API key configured for: **{', '.join(found)}**."
    return (
        "No server API key detected — open **API Settings** below to paste a free "
        "[Groq](https://console.groq.com/keys) or [Gemini](https://aistudio.google.com/apikey) key "
        "(kept only in your browser session)."
    )


def build_demo() -> gr.Blocks:
    default_provider = get_default_provider()

    with gr.Blocks(title="AI Chatbot (Groq & Gemini)") as demo:
        gr.Markdown(
            "# AI Chatbot — Groq & Google Gemini\n"
            "Fast, multi-turn AI chat powered by **free-tier Groq (`openai/gpt-oss-120b`)** or **Google Gemini (`gemini-2.0-flash`)**.\n\n"
            + _build_env_status()
        )

        with gr.Accordion("API Settings & Prompt", open=False):
            with gr.Row():
                provider = gr.Radio(
                    choices=["Groq", "Gemini"],
                    value=default_provider,
                    label="Provider",
                )
                model_input = gr.Textbox(
                    value=DEFAULT_MODELS[default_provider],
                    label="Model ID",
                    info="Defaults: openai/gpt-oss-120b (Groq) / gemini-2.0-flash (Gemini)",
                )
            api_key_input = gr.Textbox(
                type="password",
                placeholder="Optional if GROQ_API_KEY / GEMINI_API_KEY env var is set",
                label="API Key (per-session only, never saved)",
            )
            with gr.Row():
                preset = gr.Dropdown(
                    choices=list(SYSTEM_PRESETS.keys()),
                    value="General Assistant",
                    label="Assistant Mode",
                )
                temperature = gr.Slider(
                    minimum=0.0,
                    maximum=1.2,
                    value=0.7,
                    step=0.1,
                    label="Temperature",
                )
            system_prompt = gr.Textbox(
                value=SYSTEM_PRESETS["General Assistant"],
                label="System Prompt",
                lines=2,
            )

        chatbot = gr.Chatbot(type="messages", height=440, label="Conversation")
        msg = gr.Textbox(
            placeholder="Ask anything and press Enter...",
            show_label=False,
            container=False,
        )
        with gr.Row():
            send_btn = gr.Button("Send", variant="primary")
            clear_btn = gr.Button("Clear Chat")

        gr.Examples(
            examples=[
                "Explain REST vs GraphQL in 5 concise bullet points.",
                "Write a Python function to check if a string is a palindrome.",
                "Give me 3 strong resume bullet points for a full-stack project.",
            ],
            inputs=msg,
        )

        def on_provider_change(selected: str):
            return DEFAULT_MODELS.get(selected, "")

        def on_preset_change(selected: str):
            return SYSTEM_PRESETS.get(selected, SYSTEM_PRESETS["General Assistant"])

        def on_submit(
            user_message: str,
            history: list[dict],
            selected_provider: str,
            user_api_key: str,
            selected_model: str,
            sys_prompt: str,
            temp: float,
        ):
            history = list(history or [])
            text = (user_message or "").strip()
            if not text:
                return "", history

            history.append({"role": "user", "content": text})
            try:
                reply = chat_completion(
                    messages=history,
                    provider=selected_provider,
                    api_key=user_api_key,
                    model=selected_model,
                    system_prompt=sys_prompt,
                    temperature=temp,
                )
            except Exception as exc:
                history.pop()
                reply = f"**Error:** {exc}"
                return "", history + [{"role": "assistant", "content": reply}]

            history.append({"role": "assistant", "content": reply})
            return "", history

        def on_clear():
            return "", []

        provider.change(on_provider_change, [provider], [model_input])
        preset.change(on_preset_change, [preset], [system_prompt])
        msg.submit(
            on_submit,
            [msg, chatbot, provider, api_key_input, model_input, system_prompt, temperature],
            [msg, chatbot],
        )
        send_btn.click(
            on_submit,
            [msg, chatbot, provider, api_key_input, model_input, system_prompt, temperature],
            [msg, chatbot],
        )
        clear_btn.click(on_clear, None, [msg, chatbot])

    return demo


demo = build_demo()


def launch_demo(share: bool | None = None, debug: bool | None = None):
    in_colab = is_colab()
    if share is None:
        env_share = os.getenv("GRADIO_SHARE")
        if env_share is not None:
            share = env_share.lower() in ("1", "true", "yes")
        else:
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
