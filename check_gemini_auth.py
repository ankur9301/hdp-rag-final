from dotenv import load_dotenv

from src.gemini_adapter import generate_text, gemini_auth_mode

load_dotenv()

response = generate_text(
    "Reply with exactly this sentence: Gemini ADC works.",
    model_name=None,
    temperature=0.0,
    max_output_tokens=80,
)

print(f"Auth mode: {gemini_auth_mode()}")
print(response.content)
