#!/usr/bin/env python3
"""
Document Ingestion Script for RAG Knowledge Base
Processes documents and creates embeddings for retrieval
"""

import os
import sqlite3
import uuid
from typing import List
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
import time
import sys
import json

try:
    import faiss
    FAISS_AVAILABLE = True
    print(f"\033[92m✓ FAISS available for accelerated vector indexing\033[0m")
except ImportError:
    FAISS_AVAILABLE = False
    print(f"\033[93m⚠️  FAISS not available, using NumPy only\033[0m")

try:
    from PyPDF2 import PdfReader
except ImportError:
    PdfReader = None

# ---------- Config ----------
EMBED_MODEL = "mixedbread-ai/mxbai-embed-large-v1"  # HuggingFace model name
OLLAMA_MODEL = "qwen3:0.6b"  # Ollama model name
BATCH_SIZE = 64
CHUNK_TOKENS = 500  # approximate tokens per chunk
CHUNK_OVERLAP = 50
EMBEDDINGS_PATH = "data/embeddings.npy"
FAISS_INDEX_PATH = "data/embeddings.faiss"
SQLITE_DB = "data/docs.db"
VECTOR_DIM = 1024  # mxbai-embed-large output dim

# ANSI color codes
CYAN = '\033[96m'
YELLOW = '\033[93m'
GREEN = '\033[92m'
RED = '\033[91m'
BLUE = '\033[94m'
MAGENTA = '\033[95m'
RESET = '\033[0m'
BOLD = '\033[1m'
# ----------------------------

# GPU optimization
device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print(f"{MAGENTA}🔧 Using device: {device}{RESET}")

# Local PyTorch embedding function using HuggingFace
print(f"{CYAN}Loading embedding model: {EMBED_MODEL}...{RESET}")
tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL)
model = AutoModel.from_pretrained(EMBED_MODEL, dtype=torch.float16 if device != "cpu" else torch.float32)
model = model.to(device)
model.eval()

# create data dir if does not exist
os.makedirs("data", exist_ok=True)

# Optimize batch size based on device
if device.type == "cuda":
    # CUDA GPU - can handle larger batches
    BATCH_SIZE = min(128, BATCH_SIZE * 2)
    print(f"{GREEN}🚀 GPU detected! Increased batch size to {BATCH_SIZE}{RESET}")
elif device.type == "mps":
    # Apple Silicon - moderate increase
    BATCH_SIZE = min(96, BATCH_SIZE + 32)
    print(f"{GREEN}🍎 Apple Silicon detected! Increased batch size to {BATCH_SIZE}{RESET}")
else:
    print(f"{YELLOW}⚡ Using CPU - keeping batch size at {BATCH_SIZE}{RESET}")

@torch.no_grad()
def batch_embed(texts, batch_size=None):
    if batch_size is None:
        batch_size = BATCH_SIZE

    embeddings = []

    # Show progress for large batches
    total_batches = (len(texts) + batch_size - 1) // batch_size
    if total_batches > 1:
        print(f"{BLUE}  Processing {len(texts)} chunks in {total_batches} batches...{RESET}")

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]

        # Move inputs to device
        inputs = tokenizer(
            batch,
            padding=True,
            truncation=True,
            return_tensors="pt",
            max_length=512  # Limit sequence length for speed
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # Forward pass with mixed precision on GPU
        with torch.amp.autocast('cuda') if device.type == "cuda" else torch.no_grad():
            outputs = model(**inputs)

        # Use mean pooling on last_hidden_state
        last_hidden = outputs.last_hidden_state
        attention_mask = inputs["attention_mask"].unsqueeze(-1)
        masked_hidden = last_hidden * attention_mask
        summed = masked_hidden.sum(dim=1)
        counts = attention_mask.sum(dim=1)
        mean_pooled = summed / counts

        # Normalize embeddings for cosine similarity
        mean_pooled = mean_pooled / torch.norm(mean_pooled, dim=1, keepdim=True)

        # Move back to CPU and convert to numpy
        embeddings.extend(mean_pooled.cpu().float().numpy())

        # Clear GPU cache periodically
        if device.type in ["cuda", "mps"] and i % (batch_size * 4) == 0:
            torch.cuda.empty_cache() if device.type == "cuda" else None

    return embeddings

# ---------- SQLite metadata helpers ----------
def init_sqlite(db_path=SQLITE_DB):
    conn = sqlite3.connect(db_path, check_same_thread=False)
    cur = conn.cursor()
    # documents table
    cur.execute("""
    CREATE TABLE IF NOT EXISTS documents (
        doc_id TEXT PRIMARY KEY,
        doc_name TEXT,
        doc_link TEXT,
        title TEXT,
        summary TEXT,
        category TEXT,
        subcategory TEXT,
        embedding_model TEXT,
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
    )
    """)
    # chunks table
    cur.execute("""
    CREATE TABLE IF NOT EXISTS chunks (
        chunk_id TEXT PRIMARY KEY,
        doc_id TEXT,
        chunk_order INTEGER,
        chunk_text TEXT,
        token_count INTEGER,
        vector_id TEXT,
        embedding_model TEXT,
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY(doc_id) REFERENCES documents(doc_id)
    )
    """)
    conn.commit()
    return conn

# ---------- Simple chunker (by whitespace, approximate tokens) ----------
def chunk_text(text: str, chunk_size=CHUNK_TOKENS, overlap=CHUNK_OVERLAP) -> List[str]:
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = words[i:i+chunk_size]
        chunks.append(" ".join(chunk))
        i += (chunk_size - overlap)
    return chunks

# Vector storage functions with FAISS support
def save_embeddings(embeddings, path=EMBEDDINGS_PATH):
    np.save(path, embeddings)

def create_faiss_index(embeddings, path=FAISS_INDEX_PATH):
    """Create and save FAISS index for fast similarity search"""
    if not FAISS_AVAILABLE:
        return False

    try:
        embeddings_array = np.array(embeddings).astype('float32')
        dimension = embeddings_array.shape[1]

        # Create FAISS index - using IndexFlatIP for cosine similarity
        # Since embeddings are normalized, dot product = cosine similarity
        index = faiss.IndexFlatIP(dimension)

        # Add embeddings to index
        index.add(embeddings_array)

        # Save index to disk
        faiss.write_index(index, path)
        print(f"{GREEN}✓ Created FAISS index with {index.ntotal} vectors{RESET}")
        return True
    except Exception as e:
        print(f"{YELLOW}⚠️  Failed to create FAISS index: {e}{RESET}")
        return False

# ---------- LLM functions ----------
def llm_model_func(prompt, system_prompt=None, history_messages=[]):
    import requests
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
    }
    if system_prompt:
        payload["system"] = system_prompt
    if history_messages:
        payload["messages"] = history_messages

    try:
        response = requests.post("http://localhost:11434/api/generate", json=payload, stream=True)
        response.raise_for_status()
        result = ""
        for line in response.iter_lines():
            if line:
                obj = json.loads(line)
                if "response" in obj:
                    result += obj["response"]
        return result
    except Exception as e:
        print(f"{YELLOW}⚠️  LLM connection error: {e}{RESET}")
        return None

def generate_document_summary(text: str, doc_name: str) -> str:
    """Generate a concise summary of the document using LLM"""
    # Truncate text if too long (first 3000 characters for summary)
    summary_text = text[:3000] + "..." if len(text) > 3000 else text

    prompt = f"""Analyze this document and provide a concise 2-3 sentence summary that captures the main topic and key themes.

Document: {doc_name}
Content: {summary_text}

Summary:"""

    try:
        summary = llm_model_func(prompt)
        if summary and summary.strip():
            return summary.strip()
        else:
            return f"Document about {doc_name}"
    except Exception as e:
        print(f"{YELLOW}⚠️  Summary generation failed for {doc_name}: {e}{RESET}")
        return f"Document about {doc_name}"

# ---------- Document category detection ----------
def get_category_from_path(file_path: str) -> tuple[str, str]:
    """Extract category and subcategory from file path"""
    # Get relative path from docs directory
    path_parts = os.path.normpath(file_path).split(os.sep)

    # Find the docs directory index
    docs_index = -1
    for i, part in enumerate(path_parts):
        if part == 'docs':
            docs_index = i
            break

    if docs_index == -1:
        return 'uncategorized', None

    # Extract category and subcategory from path after docs/
    remaining_parts = path_parts[docs_index + 1:]

    if len(remaining_parts) == 1:
        # File directly in docs/ - use filename for category detection
        filename = remaining_parts[0]
        return detect_category_from_filename(filename), None
    elif len(remaining_parts) == 2:
        # docs/category/file.txt
        category = remaining_parts[0].lower()
        return category, None
    elif len(remaining_parts) >= 3:
        # docs/category/subcategory/file.txt
        category = remaining_parts[0].lower()
        subcategory = remaining_parts[1].lower()
        return category, subcategory

    return 'uncategorized', None

def detect_category_from_filename(filename: str) -> str:
    """Fallback category detection from filename"""
    filename_lower = filename.lower()

    if any(keyword in filename_lower for keyword in ['city', 'municipal', 'urban', 'planning', 'zoning']):
        return 'city'
    elif any(keyword in filename_lower for keyword in ['course', 'class', 'syllabus', 'curriculum', 'lesson']):
        return 'courses'
    elif any(keyword in filename_lower for keyword in ['book', 'novel', 'story', 'chapter', 'tolkien', 'ring', 'hobbit']):
        return 'books'
    else:
        return 'general'

# ---------- ingestion pipeline ----------
def ingest_document(conn, doc_name: str, doc_link: str, title: str, text: str, next_vec_id=0):
    cur = conn.cursor()
    doc_id = str(uuid.uuid4())

    # Generate document summary using LLM
    print(f"{BLUE}  Generating summary for {doc_name}...{RESET}")
    summary = generate_document_summary(text, doc_name)

    # Get document category and subcategory from path
    category, subcategory = get_category_from_path(doc_link)

    cur.execute("INSERT INTO documents(doc_id, doc_name, doc_link, title, summary, category, subcategory, embedding_model) VALUES(?,?,?,?,?,?,?,?)",
                (doc_id, doc_name, doc_link, title, summary, category, subcategory, EMBED_MODEL))
    conn.commit()

    # chunk
    chunks = chunk_text(text)
    print(f"Document {doc_name} split into {len(chunks)} chunks.")

    # Use local batch embedding with optimized batch size
    embeddings = batch_embed(chunks)
    vec_ids = []

    for order, (chunk, embedding) in enumerate(tqdm(zip(chunks, embeddings), total=len(chunks), desc=f"Chunks for {doc_name}", unit="chunk")):
        chunk_id = str(uuid.uuid4())
        vec_id = next_vec_id
        next_vec_id += 1
        vec_ids.append(vec_id)
        cur.execute("INSERT INTO chunks(chunk_id, doc_id, chunk_order, chunk_text, token_count, vector_id, embedding_model) VALUES(?,?,?,?,?,?,?)",
                    (chunk_id, doc_id, order, chunk, len(chunk.split()), str(vec_id), EMBED_MODEL))

    conn.commit()
    print(f"Document {doc_name} ingested with {len(chunks)} chunks.")
    return doc_id, vec_ids, next_vec_id, embeddings

if __name__ == "__main__":
    print(f"{CYAN}🔄 Knowledge Base Document Ingestion{RESET}")
    print(f"{CYAN}====================================={RESET}")

    # Show system info
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"{GREEN}🎮 GPU: {gpu_name} ({gpu_memory:.1f}GB){RESET}")
    elif device.type == "mps":
        print(f"{GREEN}🍎 Apple Silicon GPU with unified memory{RESET}")

    # Initialize database
    conn = init_sqlite()

    # Check if we should force re-ingestion
    force_reingest = "--force" in sys.argv

    if os.path.exists(EMBEDDINGS_PATH) and not force_reingest:
        print(f"{YELLOW}⚠️  Embeddings already exist. Use --force to re-ingest documents.{RESET}")
        sys.exit(0)

    embedding_start = time.time()
    all_embeddings = []
    next_vec_id = 0
    docs_dir = "./docs"

    if not os.path.exists(docs_dir):
        print(f"{RED}❌ Documents directory '{docs_dir}' not found.{RESET}")
        sys.exit(1)

    # Recursively find all document files
    doc_files = []
    for root, dirs, files in os.walk(docs_dir):
        for fname in files:
            if fname.lower().endswith(('.txt', '.pdf')):
                fpath = os.path.join(root, fname)
                doc_files.append(fpath)

    if not doc_files:
        print(f"{RED}❌ No .txt or .pdf files found in '{docs_dir}'.{RESET}")
        sys.exit(1)

    print(f"{CYAN}📂 Found {len(doc_files)} documents to process{RESET}")

    for fpath in tqdm(doc_files, desc="All Documents", unit="doc"):
        fname = os.path.basename(fpath)
        text = None

        if fname.lower().endswith(".txt"):
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    text = f.read()
            except UnicodeDecodeError:
                try:
                    with open(fpath, "r", encoding="latin-1") as f:
                        text = f.read()
                except Exception as e:
                    print(f"{RED}Error reading text file {fname}: {e}{RESET}")
                    continue
        elif fname.lower().endswith(".pdf"):
            if PdfReader is None:
                print(f"{YELLOW}PyPDF2 not installed, skipping PDF: {fname}{RESET}")
                continue
            try:
                reader = PdfReader(fpath)
                text = "\n".join(page.extract_text() or "" for page in reader.pages)
            except Exception as e:
                print(f"{RED}Error reading PDF {fname}: {e}{RESET}")
                continue

        if text:
            print(f"{BLUE}Processing {fname}...{RESET}")
            start_time = time.time()
            doc_id, new_vector_ids, next_vec_id, doc_embeddings = ingest_document(conn, fname, fpath, fname, text, next_vec_id)
            all_embeddings.extend(doc_embeddings)
            elapsed = time.time() - start_time
            # Get category for display
            category, subcategory = get_category_from_path(fpath)
            category_display = f"{category}" + (f"/{subcategory}" if subcategory else "")
            print(f"{GREEN}✓ Ingested {fname} ({category_display}) as doc_id {doc_id} in {BOLD}{elapsed:.2f}s{RESET}")

    # Save all embeddings
    embeddings = np.array(all_embeddings)
    save_embeddings(embeddings, EMBEDDINGS_PATH)

    # Create FAISS index if available
    faiss_created = create_faiss_index(embeddings, FAISS_INDEX_PATH)

    total_embedding_time = time.time() - embedding_start

    print(f"\n{MAGENTA}💾 Saved {len(embeddings)} embeddings.{RESET}")
    if faiss_created:
        print(f"{GREEN}💾 Created FAISS index for accelerated search.{RESET}")
    print(f"{GREEN}✅ Total document processing time: {BOLD}{total_embedding_time:.2f}s{RESET}")
    print(f"{CYAN}🎉 Ingestion complete! Ready for querying.{RESET}")