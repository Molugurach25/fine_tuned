import os
from dotenv import load_dotenv
from llama_index.llms.google_genai import GoogleGenAI

load_dotenv()

# Updated to use a confirmed model from your list
llm = GoogleGenAI(model="models/gemini-1.5-flash")

try:
    response = llm.complete("System check: confirm you are active.")
    print(f"Gemini Response: {response}")
except Exception as e:
    print(f"Connection error: {e}")
