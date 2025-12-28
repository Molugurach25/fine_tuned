import os
from pathlib import Path
from dotenv import load_dotenv
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext, Settings
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.readers.file import PyMuPDFReader

load_dotenv()

# 2025 Settings
Settings.llm = GoogleGenAI(model="gemini-2.5-flash")
Settings.embed_model = GoogleGenAIEmbedding(model_name="models/gemini-embedding-001")

# OPTIMIZED CHUNK SIZE for 84 pages across multiple papers
Settings.chunk_size = 384 
Settings.chunk_overlap = 40

base_dir = Path(__file__).resolve().parent.parent
data_dir = base_dir / "data"
storage_dir = base_dir / "storage"

def run_ingestion():
    print(f"--- Starting Ingestion for 84 Pages (9 PDFs) ---")
    
    if not data_dir.exists():
        print(f"Error: '{data_dir}' not found.")
        return

    # Using PyMuPDF to ensure complex math/Greek symbols are parsed correctly
    file_extractor = {".pdf": PyMuPDFReader()}

    documents = SimpleDirectoryReader(
        input_dir=str(data_dir),
        file_extractor=file_extractor
    ).load_data()

    print(f"Parsed {len(documents)} total pages from 9 publications.")

    # Creating the index
    index = VectorStoreIndex.from_documents(documents, show_progress=True)
    
    if not storage_dir.exists():
        storage_dir.mkdir()
        
    index.storage_context.persist(persist_dir=str(storage_dir))
    print(f"--- Ingestion Complete: Index saved to {storage_dir} ---")

if __name__ == "__main__":
    run_ingestion()
