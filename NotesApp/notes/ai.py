import anthropic
from django.conf import settings


def get_text(response):
    text = "\n".join(block.text for block in response.content if block.type == "text")
    return text.strip()


def ask_ai(prompt):
    if settings.AI_PRACTICE_MODE:
        return "Practice mode: this is a sample AI response."

    response = anthropic.Anthropic().messages.create(
        model=settings.AI_MODEL,
        max_tokens=512,
        messages=[{"role": "user", "content": prompt}],
    )
    return get_text(response)
