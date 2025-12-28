import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

# Initialize the modern client
client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

print("--- Checking Available Gemini Models ---")
try:
    for m in client.models.list():
        # Look for models that support generating content
        if "generateContent" in m.supported_actions:
            print(f"Model ID: {m.name}")
except Exception as e:
    print(f"Error connecting to API: {e}")
