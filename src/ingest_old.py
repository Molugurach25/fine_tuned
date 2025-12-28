import os
from pathlib import Path
from dotenv import load_dotenv
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext, Settings
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.readers.file import PyMuPDFReader  # Best for scientific symbols

load_dotenv()

# 1. Global settings for Gemini 2025 models
Settings.llm = GoogleGenAI(model="gemini-2.5-flash")
Settings.embed_model = GoogleGenAIEmbedding(model_name="models/gemini-embedding-001")

# 2. Setup robust pathing
base_dir = Path(__file__).resolve().parent.parent
data_dir = base_dir / "data"
storage_dir = base_dir / "storage"

def run_ingestion():
    print("--- Starting Scientific Ingestion ---")
    
    if not data_dir.exists():
        print(f"Error: '{data_dir}' not found.")
        return

    # 3. Define the specialized PDF reader to handle symbols/Greek letters
    # PyMuPDF is significantly better at encoding scientific characters than the default reader
    file_extractor = {".pdf": PyMuPDFReader()}

    print(f"Loading documents from: {data_dir}")
    documents = SimpleDirectoryReader(
        input_dir=str(data_dir),
        file_extractor=file_extractor
    ).load_data()

    print(f"Successfully parsed {len(documents)} document pages.")

    # 4. Create and persist the index
    index = VectorStoreIndex.from_documents(documents)
    
    if not storage_dir.exists():
        storage_dir.mkdir()
        
    index.storage_context.persist(persist_dir=str(storage_dir))
    print(f"--- Ingestion Complete: Index saved to {storage_dir} ---")

if __name__ == "__main__":
    run_ingestion()

