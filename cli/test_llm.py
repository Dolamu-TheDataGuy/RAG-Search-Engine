import os
from dotenv import load_dotenv
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

load_dotenv()
api_key = os.getenv("OPENROUTER_API_KEY")

if not api_key:
    raise RuntimeError("OPENROUTER_API_KEY environment variable not set")

messages: list[ChatCompletionMessageParam] = [
    {
        "role": "user",
        "content": "Why is Boot.dev such a great place to learn about RAG? Use one paragraph maximum.",
    }
]

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=api_key,
)

responses = client.chat.completions.create(
    model="openrouter/free",
    messages=messages,
)

print(responses.choices[0].message.content)

print(f"Prompt tokens: {responses.usage.prompt_tokens}")
print(f"Response tokens: {responses.usage.completion_tokens}")
