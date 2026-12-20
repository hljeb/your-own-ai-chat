import os
import gradio as gr
from google import genai

client = genai.Client()

MODEL = "gemini-3.8-flash"


def chat(message, history):
    conversation = []

    for turn in history:
        role = "User" if turn["role"] == "user" else "AI"
        conversation.append(f"{role}: {turn['content']}")

    conversation.append(f"User: {message}")

    prompt = "\n".join(conversation)
    prompt += "\nAI:"

    try:
        response = client.models.generate_content(
            model=MODEL,
            contents=prompt
        )
        return response.text or "I couldn't generate an answer."

    except Exception:
        return "Sorry, something went wrong. Please try again."


demo = gr.ChatInterface(
    fn=chat,
    title="Your Own AI Chat",
    description="Ask me anything. Let's see what we can figure out.",
    examples=[
        "Who are you?",
        "Tell me a joke.",
        "Explain artificial intelligence."
    ]
)

demo.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 7860))
)
