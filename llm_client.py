"""Module 6: Google Gemini client. The API key is read from the environment, never from code."""
import os


class LLMError(RuntimeError):
    """Raised when answer generation fails (message is safe to show the user)."""


class GeminiLLM:
    def __init__(self, api_key: str = None, model: str = None):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        # "-latest" aliases follow Google's current Flash model; override with GEMINI_MODEL if needed.
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-flash-latest")

    def generate(self, prompt: str, system: str) -> str:
        if not self.api_key:
            raise LLMError("GEMINI_API_KEY is not set. Add it to your .env file (see README).")
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=self.api_key)
            response = client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(system_instruction=system, temperature=0.0),
            )
            text = (response.text or "").strip()
        except Exception as exc:  # network, quota, bad key, unknown model ...
            detail = str(exc).replace(self.api_key, "***")[:300]   # never show the key
            raise LLMError(
                f"The language model request failed ({type(exc).__name__}): {detail} "
                "-- Check your API key, model name (GEMINI_MODEL) and rate limits."
            ) from exc
        if not text:
            raise LLMError("The language model returned an empty answer. Please try again.")
        return text
