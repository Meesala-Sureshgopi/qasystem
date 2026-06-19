import os
from google import genai
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

models = [
    "gemma-4-31b",
    "gemma-4-31b-it",
    "gemma-2-27b-it",
    "gemini-1.5-flash"
]

for m in models:
    print(f"Testing {m}...")
    try:
        response = client.models.generate_content(model=m, contents="hi")
        print(f"SUCCESS {m}: {response.text[:20]}")
    except Exception as e:
        print(f"FAILED {m}: {e}")
