# AI Chatbot — Groq & Google Gemini

[![Live Demo](https://img.shields.io/badge/Live_Demo-Render-46E3B7?style=for-the-badge&logo=render&logoColor=white)](https://ai-chatbot-groq-gemini.onrender.com)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sirshivansh/dialogpt-chatbot/blob/main/dialogpt_chatbot_colab.ipynb)

**Live Demo:** [https://ai-chatbot-groq-gemini.onrender.com](https://ai-chatbot-groq-gemini.onrender.com) *(free tier may take ~30s to wake on cold start)*

A fast, lightweight multi-turn AI chatbot powered by **free-tier Groq (`openai/gpt-oss-120b`)** or **Google Gemini (`gemini-2.0-flash`)** APIs with a clean **Gradio** web UI.

> _Originally built with local `DialoGPT-small`, upgraded to modern instruction-tuned LLMs via lightweight `httpx` REST calls — zero PyTorch download, dramatically better answers, runs anywhere for free._

## Features
- **Dual free-tier LLM providers** — switch between **Groq (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`)** and **Google Gemini (`gemini-2.0-flash`)** right in the UI.
- **Ultra-lightweight** — only `gradio` and `httpx` required (installs in seconds, no GPU or 500 MB model weights).
- **Per-session multi-turn chat** — clean `type="messages"` Gradio history, assistant mode presets (*General Assistant*, *Coding Tutor*, *Concise Explainer*), custom system prompt, and temperature control.
- **BYO key friendly** — supports server env vars (`GROQ_API_KEY`, `GEMINI_API_KEY`) or per-session password input in the UI (never saved or logged).
- **Free hosting ready** — runs 100% free on **Render**, **Google Colab**, or locally.

## Project Structure
```text
dialogpt-chatbot/
├── app.py                        # Gradio web UI (auto share=True on Colab)
├── llm_client.py                 # Minimal Groq & Gemini REST client (httpx)
├── chatbot.py                    # Terminal CLI chatbot
├── ui.py                         # Backward-compatible launcher
├── dialogpt_chatbot_colab.ipynb  # Ready-to-run Google Colab launcher
├── requirements.txt              # Only gradio + httpx
├── .env.example                  # Free API key template
├── LICENSE                       # MIT License
└── README.md
```

## Get a Free API Key (30 seconds)
- **Groq (default):** [console.groq.com/keys](https://console.groq.com/keys) → set `GROQ_API_KEY`
- **Google Gemini:** [aistudio.google.com/apikey](https://aistudio.google.com/apikey) → set `GEMINI_API_KEY`

## Option 1: Always-On Free Web Demo (Render)
This repo includes a ready-to-use [`render.yaml`](./render.yaml) Blueprint:
1. Push/connect this repo on [render.com](https://render.com) → **New → Blueprint** (or **New Web Service (Free)**).
2. **Build Command:** `pip install -r requirements.txt`
3. **Start Command:** `python app.py`
4. Add env var: `GROQ_API_KEY` (and/or `GEMINI_API_KEY`). Render provides `PORT` automatically and pins `PYTHON_VERSION=3.11.11`.

## Option 2: Instant Free Demo (Google Colab)
1. Click the **Open In Colab** badge above.
2. Run the 3 cells (install takes ~5 seconds — no GPU required).
3. Open the printed `https://xxxx.gradio.live` link.

## Option 3: Run Locally
```bash
git clone https://github.com/sirshivansh/dialogpt-chatbot.git
cd dialogpt-chatbot
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add your GROQ_API_KEY or GEMINI_API_KEY
python app.py
```
Open `http://localhost:7860` (or run `python chatbot.py` for CLI mode).

## License
MIT — see [LICENSE](./LICENSE).
