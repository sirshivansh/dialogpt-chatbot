# DialoGPT Chatbot

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sirshivansh/dialogpt-chatbot/blob/main/dialogpt_chatbot_colab.ipynb)

Interactive multi-turn conversational chatbot powered by **Hugging Face `microsoft/DialoGPT-small`**, **PyTorch**, and **Gradio**.

## Features
- **100% Free Live Demo on Google Colab** — click **Open In Colab** above to get a live public `https://*.gradio.live` URL with zero paid hosting (no Hugging Face PRO plan required).
- **Multi-user safe sessions** — conversation token history lives in per-user `gr.State` instead of a shared global variable.
- **Context-window truncation** — automatically trims older turns (`MAX_CONTEXT_TOKENS=896`) so long chats never hit token limits.
- **CPU & GPU auto-detection** — uses CUDA when available (e.g., Colab T4) and falls back cleanly to CPU.
- **Auto `share=True` on Colab** — detects Google Colab automatically and enables a public Gradio link; locally defaults to `share=False` unless `GRADIO_SHARE=true`.

## Project Structure
```text
dialogpt-chatbot/
├── app.py                        # Gradio web UI (auto share=True on Colab)
├── dialogpt_chatbot_colab.ipynb  # Ready-to-run Google Colab launcher
├── ui.py                         # Backward-compatible launcher forwarding to app.py
├── chatbot.py                    # Minimal CLI chatbot loop
├── requirements.txt              # Cross-platform Python dependencies
├── LICENSE                       # MIT License
└── README.md
```

## Option 1: Free Live Public Demo on Google Colab
1. Click the **Open In Colab** badge at the top of this README.
2. Run the 3 cells (`git clone` → `pip install` → `launch_demo(share=True, debug=True)`).
3. Open the printed **`https://xxxx.gradio.live`** public link.

> _Note: Free Gradio share links stay live while the Colab runtime is active (and expire after ~72 hours or when the session disconnects). Hugging Face Gradio/Docker compute Spaces now require a paid PRO plan; only Static Spaces are free._

## Option 2: Run Locally
```bash
git clone https://github.com/sirshivansh/dialogpt-chatbot.git
cd dialogpt-chatbot
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```
Open `http://localhost:7860` in your browser. For a public link from your local machine, set `GRADIO_SHARE=true` before running `python app.py`. For the terminal version, run `python chatbot.py`.

## Environment Variables
| Variable | Default | Purpose |
| --- | --- | --- |
| `MODEL_NAME` | `microsoft/DialoGPT-small` | Hugging Face causal LM model ID |
| `MAX_CONTEXT_TOKENS` | `896` | Max conversation tokens kept in context |
| `MAX_NEW_TOKENS` | `128` | Max tokens generated per reply |
| `GRADIO_SHARE` | `true` on Colab, `false` locally | Enable public `*.gradio.live` link |
| `PORT` | `7860` | Local web server port |

## License
MIT — see [LICENSE](./LICENSE).
