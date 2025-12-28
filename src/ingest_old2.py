import os
from pathlib import Path
from dotenv import load_dotenv
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext, Settings
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.readers.file import PyMuPDFReader

load_dotenv()

# 1. 2025 Settings: Optimized for Multi-Document RAG
Settings.llm = GoogleGenAI(model="gemini-2.5-flash")
Settings.embed_model = GoogleGenAIEmbedding(model_name="models/gemini-embedding-001")

# REDUCE CHUNK SIZE: This creates more "nodes" for the generator to work with,
# making it much easier to reach your 100+ question goal.
Settings.chunk_size = 512 
Settings.chunk_overlap = 50

base_dir = Path(__file__).resolve().parent.parent
data_dir = base_dir / "data"
storage_dir = base_dir / "storage"

def run_ingestion():
    print("--- Starting Multi-Document Scientific Ingestion ---")
    
    if not data_dir.exists():
        print(f"Error: '{data_dir}' not found.")
        return

    # Use PyMuPDF for all PDFs to ensure Greek symbols/math stay intact
    file_extractor = {".pdf": PyMuPDFReader()}

    print(f"Reading documents from: {data_dir}")
    # SimpleDirectoryReader automatically picks up all new files in the folder
    documents = SimpleDirectoryReader(
        input_dir=str(data_dir),
        file_extractor=file_extractor
    ).load_data()

    print(f"Successfully parsed {len(documents)} total pages from multiple files.")

    # 4. Create Index (this will now have significantly more nodes)
    index = VectorStoreIndex.from_documents(documents, show_progress=True)
    
    if not storage_dir.exists():
        storage_dir.mkdir()
        
    index.storage_context.persist(persist_dir=str(storage_dir))
    print(f"--- Ingestion Complete: Index with {len(documents)} pages saved to {storage_dir} ---")

if __name__ == "__main__":
    run_ingestion()
