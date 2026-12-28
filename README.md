---
title: DialoGPT Chatbot
emoji: "💬"
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: "5.34.2"
app_file: app.py
pinned: false
license: mit
---

# DialoGPT Chatbot

Interactive multi-turn conversational chatbot powered by **Hugging Face `microsoft/DialoGPT-small`**, **PyTorch**, and **Gradio**.

## Features
- **Multi-user safe sessions** — conversation token history lives in per-user `gr.State` instead of a shared global variable.
- **Context-window truncation** — automatically trims older turns (`MAX_CONTEXT_TOKENS=896`) so long chats never hit token limits.
- **CPU & GPU auto-detection** — runs smoothly on free CPU tiers (like Hugging Face Spaces) or CUDA GPUs when available.
- **Configurable via environment variables** — override `MODEL_NAME`, `MAX_CONTEXT_TOKENS`, `MAX_NEW_TOKENS`, `PORT`, or `GRADIO_SHARE`.

## Project Structure
```text
dialogpt-chatbot/
├── app.py            # Gradio web UI (Hugging Face Spaces entry point)
├── ui.py             # Backward-compatible launcher forwarding to app.py
├── chatbot.py        # Minimal CLI chatbot loop
├── requirements.txt  # Cross-platform Python dependencies
├── LICENSE           # MIT License
└── README.md
```

## Run Locally
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```
Open `http://localhost:7860` in your browser. For the terminal version, run `python chatbot.py`.

## Deploy to Hugging Face Spaces (Free, 2 Minutes)
1. Go to [huggingface.co/new-space](https://huggingface.co/new-space).
2. Choose **Gradio** SDK and **CPU basic (free)**.
3. Push this repository (or upload `app.py`, `requirements.txt`, and `README.md`).
4. Hugging Face reads the YAML header above and launches `app.py` automatically.

## License
MIT — see [LICENSE](./LICENSE).
