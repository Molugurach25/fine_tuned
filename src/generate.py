import os, json, time
from pathlib import Path
from dotenv import load_dotenv
from llama_index.core import StorageContext, load_index_from_storage, Settings
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.core.llama_dataset.generator import RagDatasetGenerator

load_dotenv()

# 1. UPGRADED MODEL: Gemini 2.0 Flash (Optimized for high-throughput tasks)
Settings.llm = GoogleGenAI(model="gemini-2.0-flash", temperature=0.7)
Settings.embed_model = GoogleGenAIEmbedding(model_name="models/gemini-embedding-001")

base_dir = Path(__file__).resolve().parent.parent
storage_dir = base_dir / "storage"
output_file = base_dir / "finetuning_dataset.jsonl"

def generate_full_dataset(target_size=75):
    print("--- Loading Index (Billing Enabled) ---")
    storage_context = StorageContext.from_defaults(persist_dir=str(storage_dir))
    index = load_index_from_storage(storage_context)
    nodes = list(index.docstore.docs.values())
    
    # Using modern RagDatasetGenerator
    dataset_generator = RagDatasetGenerator(
        nodes=nodes,
        num_questions_per_chunk=3,
        show_progress=True
    )

    print(f"--- Stage 1: Generating {target_size} Questions ---")
    # With billing, can generate in larger chunks
    rag_dataset = dataset_generator.generate_dataset_from_nodes()
    
    print(f"--- Stage 2: Formatting {len(rag_dataset.examples)} pairs ---")
    
    count = 0
    with open(output_file, "a", encoding="utf-8") as f:
        for example in rag_dataset.examples:
            if count >= target_size: break
            
            payload = {
                "contents": [
                    {"role": "user", "parts": [{"text": example.query}]},
                    {"role": "model", "parts": [{"text": example.reference_answer}]}
                ]
            }
            f.write(json.dumps(payload) + "\n")
            count += 1
            
            # REDUCED SLEEP: 1 second is enough for RPM (1,000+)
            time.sleep(1) 
            
            if count % 10 == 0:
                print(f"Progress: {count}/{target_size} pairs saved.")

    print(f"--- Success: {output_file} complete ---")

if __name__ == "__main__":
    # Can now easily set this to 100+ without daily quota errors
    generate_full_dataset(target_size=100)

