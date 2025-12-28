import os
from dotenv import load_dotenv
from llama_index.llms.google_genai import GoogleGenAI

load_dotenv()

# RECOMMENDED: Use 'gemini-2.5-flash' for stable performance 
# OR 'gemini-3-flash' for the latest frontier capabilities (late 2025)
llm = GoogleGenAI(model="gemini-2.5-flash")

try:
    # Use the complete method for a simple system check
    response = llm.complete("System check: confirm you are active.")
    print(f"Gemini Response: {response}")
except Exception as e:
    # This will catch issues like invalid API keys or network errors
    print(f"Connection error: {e}")
