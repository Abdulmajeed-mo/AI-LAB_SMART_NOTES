from contextlib import contextmanager

import anthropic
from django.conf import settings


class AIError(Exception):
    pass


@contextmanager
def handle_ai_errors():
    try:
        yield
    except anthropic.AuthenticationError as exc:
        raise AIError("AI authentication failed. Check the API configuration.") from exc
    except anthropic.RateLimitError as exc:
        raise AIError("Too many AI requests. Please try again later.") from exc
    except anthropic.APIStatusError as exc:
        raise AIError("The AI service returned an error. Please try again later.") from exc
    except anthropic.APIConnectionError as exc:
        raise AIError("Could not connect to the AI service. Please try again.") from exc
    except anthropic.AnthropicError as exc:
        raise AIError("AI is unavailable. Check the AI settings.") from exc
    except ValueError as exc:
        raise AIError("The AI response was invalid. Please try again.") from exc


def get_text(response):
    if response.stop_reason != "end_turn":
        raise AIError("The AI response was incomplete. Please try again.")
    text = "\n".join(block.text for block in response.content if block.type == "text")
    if not text.strip():
        raise AIError("The AI returned no text. Please try again.")
    return text.strip()


def ask_ai(prompt):
    if settings.AI_PRACTICE_MODE:
        return "Practice mode: this is a sample AI response."

    with handle_ai_errors():
        response = anthropic.Anthropic().messages.create(
            model=settings.AI_MODEL,
            max_tokens=512,
            messages=[{"role": "user", "content": prompt}],
        )
        return get_text(response)
