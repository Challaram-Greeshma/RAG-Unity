import time


def invoke_llm(llm, messages, attempts: int = 6):
    """Call a chat model, backing off when Gemini returns a temporary quota error."""
    delay = 5.0
    for attempt in range(1, attempts + 1):
        try:
            return llm.invoke(messages)
        except Exception as exc:
            message = str(exc)
            retryable = any(
                token in message
                for token in (
                    "429",
                    "RESOURCE_EXHAUSTED",
                    "503",
                    "UNAVAILABLE",
                    "timeout",
                    "Timeout",
                    "DEADLINE_EXCEEDED",
                )
            )
            if not retryable or attempt == attempts:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 40.0)
