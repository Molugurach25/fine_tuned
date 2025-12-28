import os
from dotenv import load_dotenv
from llama_index.core import StorageContext, load_index_from_storage, Settings
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding

load_dotenv()

# Must match the settings used during ingestion
Settings.llm = GoogleGenAI(model="gemini-2.5-flash")
Settings.embed_model = GoogleGenAIEmbedding(model_name="models/gemini-embedding-001")

def run_query():
    # Load the index from the storage directory
    storage_context = StorageContext.from_defaults(persist_dir="./storage")
    index = load_index_from_storage(storage_context)

    # Create a query engine
    query_engine = index.as_query_engine()

    # Ask a question
    question = "Summarize the key points from the uploaded documents."
    response = query_engine.query(question)

    print(f"\n--- Question: {question} ---")
    print(f"--- Response ---\n{response}")

if __name__ == "__main__":
    run_query()
