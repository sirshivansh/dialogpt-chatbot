"""Backward-compatible launcher forwarding to app.py."""
import os
from app import demo

if __name__ == "__main__":
    share = os.getenv("GRADIO_SHARE", "false").lower() in ("1", "true", "yes")
    demo.launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.getenv("PORT", os.getenv("GRADIO_SERVER_PORT", "7860"))),
        share=share,
    )
