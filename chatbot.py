"""CLI chatbot powered by Groq or Google Gemini free-tier APIs."""
from llm_client import chat_completion, get_default_provider


def main():
    provider = get_default_provider()
    print(f"AI Chatbot CLI ({provider}) — type 'exit' to quit.\n")
    history: list[dict[str, str]] = []

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            print("Goodbye!")
            break

        history.append({"role": "user", "content": user_input})
        try:
            reply = chat_completion(messages=history, provider=provider)
        except Exception as exc:
            print(f"Error: {exc}\n")
            history.pop()
            continue

        history.append({"role": "assistant", "content": reply})
        print(f"Bot: {reply}\n")


if __name__ == "__main__":
    main()
