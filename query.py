#!/usr/bin/env python3
"""
Question/Answer Retrieval Script for RAG Knowledge Base
Queries the knowledge base and provides answers using LLM
"""

import os
import sqlite3
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from typing import List, Dict
import time
import sys
import json
import argparse

try:
    import faiss
    FAISS_AVAILABLE = True
    print(f"\033[92m✓ FAISS available for accelerated vector search\033[0m")
except ImportError:
    FAISS_AVAILABLE = False
    print(f"\033[93m⚠️  FAISS not available, using NumPy for vector search\033[0m")


# ---------- Config ----------
EMBED_MODEL = "mixedbread-ai/mxbai-embed-large-v1"  # HuggingFace model name
EMBEDDINGS_PATH = "data/embeddings.npy"
FAISS_INDEX_PATH = "data/embeddings.faiss"
SQLITE_DB = "data/docs.db"
VECTOR_DIM = 1024  # mxbai-embed-large output dim

# LLM Backend Configuration
DEFAULT_BACKEND = "ollama"
OLLAMA_MODEL = "qwen3:0.6b"  # Ollama model name
OLLAMA_URL = "http://localhost:11434"
VLLM_MODEL = "Qwen/Qwen3-8B"  # vLLM model name
VLLM_URL = "http://localhost:8000"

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

# GPU optimization - use CPU for embeddings when vLLM is running
device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
# device = torch.device("cpu")  # Force CPU to avoid GPU memory conflicts with vLLM
print(f"{CYAN}Using device: {device}{RESET}")

# Load embedding model
print(f"{CYAN}Loading embedding model: {EMBED_MODEL}...{RESET}")
tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL)
model = AutoModel.from_pretrained(EMBED_MODEL, dtype=torch.float16 if device != "cpu" else torch.float32)
model = model.to(device)
model.eval()

print(f"{MAGENTA}🔧 Query system using device: {device}{RESET}")


@torch.no_grad()
def batch_embed(texts, batch_size=32):
    embeddings = []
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

    return embeddings

# ---------- SQLite helpers ----------
def init_sqlite(db_path=SQLITE_DB):
    conn = sqlite3.connect(db_path, check_same_thread=False)
    return conn

# Vector search functions with FAISS support
def load_embeddings(path=EMBEDDINGS_PATH):
    return np.load(path)

def load_faiss_index(path=FAISS_INDEX_PATH):
    """Load FAISS index if available"""
    if FAISS_AVAILABLE and os.path.exists(path):
        index = faiss.read_index(path)
        return index
    return None

def cosine_similarity_search(query_embedding, embeddings, top_k=5):
    """NumPy-based cosine similarity search (fallback)"""
    # Compute cosine similarity
    similarities = np.dot(embeddings, query_embedding)
    # Get top k indices
    top_indices = np.argsort(similarities)[::-1][:top_k]
    top_scores = similarities[top_indices]
    return top_indices, top_scores

def faiss_similarity_search(query_embedding, faiss_index, top_k=5):
    """FAISS-based similarity search (faster)"""
    query_embedding = query_embedding.reshape(1, -1).astype('float32')
    scores, indices = faiss_index.search(query_embedding, top_k)
    return indices[0], scores[0]

def similarity_search(query_embedding, embeddings=None, faiss_index=None, top_k=5):
    """Unified similarity search - uses FAISS if available, otherwise NumPy"""
    if FAISS_AVAILABLE and faiss_index is not None:
        return faiss_similarity_search(query_embedding, faiss_index, top_k)
    else:
        return cosine_similarity_search(query_embedding, embeddings, top_k)

# ---------- Query/retrieval ----------
def retrieve_topk(conn, embeddings, query: str, top_k=6, category_filter=None, include_context=True, context_window=2, faiss_index=None):
    # Embed the query
    q_emb = batch_embed([query], batch_size=1)[0]

    # Get top k similar embeddings using unified search
    top_indices, top_scores = similarity_search(q_emb, embeddings, faiss_index, top_k * 3)  # Get more candidates for filtering

    cur = conn.cursor()
    results = []
    seen_chunks = set()  # Track chunks we've already included

    for vec_id, score in zip(top_indices, top_scores):
        if category_filter:
            # Filter by category (and subcategory if specified)
            cur.execute("""
                SELECT c.chunk_id, c.doc_id, c.chunk_text, d.category, d.subcategory
                FROM chunks c
                JOIN documents d ON c.doc_id = d.doc_id
                WHERE c.vector_id = ? AND d.category = ?
            """, (str(vec_id), category_filter))
        else:
            cur.execute("""
                SELECT c.chunk_id, c.doc_id, c.chunk_text, d.category, d.subcategory
                FROM chunks c
                JOIN documents d ON c.doc_id = d.doc_id
                WHERE c.vector_id = ?
            """, (str(vec_id),))

        row = cur.fetchone()
        if row:
            chunk_id, doc_id, chunk_text, category, subcategory = row

            # Get chunk_order for this chunk to find neighboring chunks
            cur.execute("SELECT chunk_order FROM chunks WHERE chunk_id = ?", (chunk_id,))
            order_row = cur.fetchone()
            if not order_row:
                continue
            chunk_order = order_row[0]

            # Add the main matching chunk
            if chunk_id not in seen_chunks:
                results.append({
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "chunk_text": chunk_text,
                    "category": category,
                    "subcategory": subcategory,
                    "score": float(score),
                    "is_match": True
                })
                seen_chunks.add(chunk_id)

            # Add context chunks if requested
            if include_context:
                # Get neighboring chunks from the same document using chunk_order
                for offset in range(-context_window, context_window + 1):
                    if offset == 0:  # Skip the main chunk (already added)
                        continue

                    # Calculate the target chunk_order for neighboring chunks
                    target_chunk_order = chunk_order + offset

                    # Find chunk with this order in the same document
                    if category_filter:
                        cur.execute("""
                            SELECT c.chunk_id, c.doc_id, c.chunk_text, d.category, d.subcategory
                            FROM chunks c
                            JOIN documents d ON c.doc_id = d.doc_id
                            WHERE c.chunk_order = ? AND c.doc_id = ? AND d.category = ?
                        """, (target_chunk_order, doc_id, category_filter))
                    else:
                        cur.execute("""
                            SELECT c.chunk_id, c.doc_id, c.chunk_text, d.category, d.subcategory
                            FROM chunks c
                            JOIN documents d ON c.doc_id = d.doc_id
                            WHERE c.chunk_order = ? AND c.doc_id = ?
                        """, (target_chunk_order, doc_id))

                    context_row = cur.fetchone()
                    if context_row:
                        ctx_chunk_id, ctx_doc_id, ctx_chunk_text, ctx_category, ctx_subcategory = context_row
                        if ctx_chunk_id not in seen_chunks:
                            results.append({
                                "chunk_id": ctx_chunk_id,
                                "doc_id": ctx_doc_id,
                                "chunk_text": ctx_chunk_text,
                                "category": ctx_category,
                                "subcategory": ctx_subcategory,
                                "score": float(score) * 0.8,  # Slightly lower score for context chunks
                                "is_match": False,
                                "context_offset": offset
                            })
                            seen_chunks.add(ctx_chunk_id)

            # Stop when we have enough main matching results (not counting context)
            main_matches = len([r for r in results if r.get("is_match", True)])
            if main_matches >= top_k:
                break

    return results

# ---------- Compose RAG prompt ----------
def build_rag_prompt(query: str, retrieved_chunks: List[Dict], max_tokens_context=1500) -> str:
    # Sort by is_match first (main matches first), then by score
    sorted_chunks = sorted(retrieved_chunks, key=lambda x: (not x.get("is_match", True), -x["score"]))

    # Build context with clear separation between main matches and context
    context = []
    total_tokens = 0

    main_chunks = []
    context_chunks = []

    for r in sorted_chunks:
        t = r["chunk_text"]
        token_count = len(t.split())
        if total_tokens + token_count > max_tokens_context:
            break

        if r.get("is_match", True):
            main_chunks.append(f"[MAIN MATCH] {t}")
        else:
            offset = r.get("context_offset", 0)
            context_chunks.append(f"[CONTEXT {offset:+d}] {t}")

        total_tokens += token_count

    # Combine main matches and context chunks
    context = main_chunks + context_chunks

    prompt = f"Use the following context to answer VERY concisely the question. Main matches are most relevant, context provides additional information. If the answer is not in the context, say 'I don't know'.\n\nContext:\n" + "\n---\n".join(context) + f"\n\nQuestion: {query}\nAnswer:"
    return prompt

# ---------- LLM functions ----------
def llm_ollama(prompt, model=None, url=None, system_prompt=None, history_messages=[]):
    """Ollama backend for LLM calls"""
    import requests

    model = model or OLLAMA_MODEL
    url = url or OLLAMA_URL

    payload = {
        "model": model,
        "prompt": prompt,
    }
    if system_prompt:
        payload["system"] = system_prompt
    if history_messages:
        payload["messages"] = history_messages

    try:
        response = requests.post(f"{url}/api/generate", json=payload, stream=True)
        response.raise_for_status()
        result = ""
        for line in response.iter_lines():
            if line:
                obj = json.loads(line)
                if "response" in obj:
                    result += obj["response"]
        return result
    except Exception as e:
        return f"Error connecting to Ollama: {e}"

def llm_vllm(prompt, model=None, url=None, system_prompt=None, history_messages=[], max_tokens=512, temperature=0.7):
    """vLLM backend for LLM calls"""
    import requests

    model = model or VLLM_MODEL
    url = url or VLLM_URL

    # Combine system prompt and user prompt
    full_prompt = prompt
    if system_prompt:
        full_prompt = f"{system_prompt}\n\n{prompt}"

    payload = {
        "model": model,
        "prompt": full_prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
        "stop": ["\n\n", "Question:", "Answer:", "Context:", "---", "Question ", "Answer ", "\n###"],
        "top_p": 0.9,
        "frequency_penalty": 0.0,
        "presence_penalty": 0.0
    }

    try:
        response = requests.post(f"{url}/v1/completions", json=payload)
        response.raise_for_status()
        result = response.json()
        if "choices" in result and len(result["choices"]) > 0:
            return result["choices"][0]["text"].strip()
        else:
            return "No response from vLLM"
    except Exception as e:
        return f"Error connecting to vLLM: {e}"

# Global LLM configuration
LLM_BACKEND = DEFAULT_BACKEND
LLM_CONFIG = {}

def set_llm_backend(backend, **kwargs):
    """Set the LLM backend and configuration"""
    global LLM_BACKEND, LLM_CONFIG
    LLM_BACKEND = backend
    LLM_CONFIG = kwargs

def llm_model_func(prompt, system_prompt=None, history_messages=[]):
    """Unified LLM interface - routes to appropriate backend"""
    if LLM_BACKEND == "ollama":
        return llm_ollama(
            prompt,
            model=LLM_CONFIG.get("model"),
            url=LLM_CONFIG.get("url"),
            system_prompt=system_prompt,
            history_messages=history_messages
        )
    elif LLM_BACKEND == "vllm":
        return llm_vllm(
            prompt,
            model=LLM_CONFIG.get("model"),
            url=LLM_CONFIG.get("url"),
            system_prompt=system_prompt,
            history_messages=history_messages,
            max_tokens=LLM_CONFIG.get("max_tokens", 512),
            temperature=LLM_CONFIG.get("temperature", 0.7)
        )
    else:
        return f"Unknown LLM backend: {LLM_BACKEND}"

def detect_question_category(question: str, available_categories: list) -> str:
    """Use LLM to detect the most relevant category for a question"""
    categories_str = ", ".join(available_categories)

    prompt = f"""Analyze this question and determine which category it belongs to from the available categories.

Available categories: {categories_str}

Question: "{question}"

Respond with ONLY the category name (one word). If uncertain, choose the most likely category.

Category:"""

    try:
        result = llm_model_func(prompt).strip().lower()
        # Clean up the result - take only the first word
        result = result.split()[0] if result.split() else ""

        # Check if the result is in available categories
        if result in [cat.lower() for cat in available_categories]:
            return result
        else:
            # Fallback to keyword matching
            question_lower = question.lower()
            for category in available_categories:
                if category.lower() in question_lower:
                    return category.lower()

            return None  # No category detected
    except Exception as e:
        print(f"{YELLOW}⚠️  Category detection failed: {e}{RESET}")
        return None

def process_question(args):
    """Process a single question with timing"""
    question, conn, embeddings, category_filter, use_auto_category, faiss_index, top_k = args

    # Auto-detect category if not provided
    if not category_filter and use_auto_category:
        available_categories = get_available_categories(conn)
        detected_category = detect_question_category(question, available_categories)
        if detected_category:
            category_filter = detected_category

    # Time retrieval
    retrieval_start = time.time()
    results = retrieve_topk(conn, embeddings, question, top_k=top_k, category_filter=category_filter, faiss_index=faiss_index)
    prompt = build_rag_prompt(question, results)
    retrieval_time = time.time() - retrieval_start

    # Time LLM call
    llm_start = time.time()
    answer = llm_model_func(prompt)
    llm_time = time.time() - llm_start

    return question, prompt, answer, retrieval_time, llm_time, results, category_filter

def get_available_categories(conn):
    """Get list of available document categories"""
    cur = conn.cursor()
    cur.execute("SELECT DISTINCT category FROM documents ORDER BY category")
    categories = [row[0] for row in cur.fetchall()]
    return categories

def interactive_mode(conn, embeddings, faiss_index=None):
    """Interactive question/answer mode"""
    print(f"{CYAN}🤖 Interactive Q&A Mode{RESET}")

    # Show available categories
    categories = get_available_categories(conn)
    print(f"{BLUE}📋 Available categories: {', '.join(categories)}{RESET}")
    print(f"{YELLOW}Commands:{RESET}")
    print(f"  • Just ask a question to search all categories")
    print(f"  • Use '@category question' to filter by category")
    print(f"  • Type 'quit' to exit")

    while True:
        try:
            user_input = input(f"\n{CYAN}❓ Question: {RESET}").strip()
            if user_input.lower() in ['quit', 'exit', 'q']:
                break

            if not user_input:
                continue

            # Parse category filter
            category_filter = None
            question = user_input

            if user_input.startswith('@'):
                parts = user_input.split(' ', 1)
                if len(parts) == 2:
                    category_filter = parts[0][1:]  # Remove '@'
                    question = parts[1]
                    if category_filter not in categories:
                        print(f"{RED}❌ Unknown category '{category_filter}'. Available: {', '.join(categories)}{RESET}")
                        continue

            start_time = time.time()
            _, prompt, answer, retrieval_time, llm_time, results, used_category = process_question((question, conn, embeddings, category_filter, False, faiss_index, 6))
            total_time = time.time() - start_time

            # Show category info if filtering
            if category_filter:
                print(f"{BLUE}🔍 Searching in category: {category_filter}{RESET}")

            # Show source categories
            if results:
                source_categories = list(set(r['category'] for r in results))
                print(f"{MAGENTA}📚 Sources: {', '.join(source_categories)}{RESET}")

            print(f"{GREEN}🤖 Answer:{RESET} {answer}")
            print(f"{CYAN}⏱️  Timing:{RESET} Total: {BOLD}{total_time:.2f}s{RESET} (Retrieval: {retrieval_time:.2f}s, LLM: {llm_time:.2f}s)")

        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"{RED}❌ Error: {e}{RESET}")

    print(f"\n{CYAN}👋 Goodbye!{RESET}")

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="RAG Knowledge Base Query System")

    # LLM Backend options
    parser.add_argument("--backend", "-b", choices=["ollama", "vllm"], default=DEFAULT_BACKEND,
                        help="LLM backend to use (default: %(default)s)")
    parser.add_argument("--model", "-m", type=str,
                        help="Model name (overrides default for backend)")
    parser.add_argument("--url", "-u", type=str,
                        help="Backend URL (overrides default)")

    # vLLM specific options
    parser.add_argument("--max-tokens", type=int, default=512,
                        help="Maximum tokens for vLLM (default: %(default)s)")
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="Temperature for vLLM (default: %(default)s)")

    # Mode options
    parser.add_argument("--interactive", "-i", action="store_true",
                        help="Run in interactive mode")

    # Search options
    parser.add_argument("--top-k", type=int, default=6,
                        help="Number of top results to retrieve (default: %(default)s)")

    return parser.parse_args()

if __name__ == "__main__":
    # Parse command line arguments
    args = parse_arguments()

    print(f"{CYAN}🔍 Knowledge Base Query System{RESET}")
    print(f"{CYAN}==============================={RESET}")

    # Configure LLM backend
    llm_config = {}
    if args.model:
        llm_config["model"] = args.model
    if args.url:
        llm_config["url"] = args.url
    if args.backend == "vllm":
        llm_config["max_tokens"] = args.max_tokens
        llm_config["temperature"] = args.temperature

    set_llm_backend(args.backend, **llm_config)
    print(f"{MAGENTA}🤖 Using {args.backend.upper()} backend{RESET}")
    if llm_config:
        config_str = ", ".join(f"{k}={v}" for k, v in llm_config.items())
        print(f"{BLUE}⚙️  Config: {config_str}{RESET}")

    # Check if embeddings exist
    if not os.path.exists(EMBEDDINGS_PATH):
        print(f"{RED}❌ No embeddings found. Run 'python ingest.py' first to process documents.{RESET}")
        sys.exit(1)

    if not os.path.exists(SQLITE_DB):
        print(f"{RED}❌ No database found. Run 'python ingest.py' first to process documents.{RESET}")
        sys.exit(1)

    # Load embeddings and connect to database
    print(f"{CYAN}📁 Loading embeddings...{RESET}")
    load_start = time.time()
    embeddings = load_embeddings(EMBEDDINGS_PATH)
    load_time = time.time() - load_start
    print(f"{GREEN}✓ Loaded {len(embeddings)} embeddings in {BOLD}{load_time:.2f}s{RESET}")

    # Try to load FAISS index
    faiss_index = load_faiss_index(FAISS_INDEX_PATH)
    if faiss_index is not None:
        print(f"{GREEN}✓ Loaded FAISS index for accelerated search{RESET}")
    else:
        print(f"{YELLOW}⚠️  FAISS index not found, using NumPy search{RESET}")

    conn = init_sqlite()

    # Run in interactive or batch mode
    if args.interactive:
        interactive_mode(conn, embeddings, faiss_index)
    else:
        # Predefined questions for testing
        questions = [
            "West Lafayette city code: when is a parking permit valid?",
            "West Lafayette city code: where a pedal carriage shall is not to be operated on?",
            "West Lafayette city code: when is a waiver of required public improvements needed?",
            "West Lafayette School: what is the grade level for AP computer science?", 
            "Lord of rings: Who is the true author of The Red Book of Westmarch within the story?",
            "Lord of rings: What is the significance of the One Ring's inscription?",
            "Lord of rings: Why does Gandalf fear Saruman's counsel at Isengard?",
            "Lord of rings: What role does Tom Bombadil play in the story?",
            "Lord of rings: How does Boromir fall to temptation?",
            "Lord of rings: What is the significance of Galadriel's refusal of the Ring?",
            "Lord of rings: How does Samwise Gamgee prove himself the true Ring-bearer?",
            "Lord of rings: What role does Gollum ultimately play in the Ring's destruction?",
            "Lord of rings: What is the Scouring of the Shire, and why is it important?",
            "Lord of rings: Why does Frodo leave Middle-earth at the end?"
        ]

        # Process questions and display results with timing and colors
        print(f"{CYAN}🚀 Processing {len(questions)} questions...{RESET}")
        total_retrieval_time = 0
        total_llm_time = 0
        batch_start = time.time()

        for i, question in enumerate(questions, 1):
            question, prompt, answer, retrieval_time, llm_time, results, detected_category = process_question((question, conn, embeddings, None, True, faiss_index, args.top_k))
            total_retrieval_time += retrieval_time
            total_llm_time += llm_time

            print(f"\n{YELLOW}❓ Question {i}/{len(questions)}:{RESET} {question}")

            # Show auto-detected category
            if detected_category:
                print(f"{MAGENTA}🎯 Auto-detected category: {detected_category}{RESET}")

            # Show source categories
            if results:
                source_categories = list(set(f"{r['category']}" + (f"/{r['subcategory']}" if r['subcategory'] else "") for r in results))
                print(f"{BLUE}📚 Sources: {', '.join(source_categories)}{RESET}")

            print(f"{BLUE}📄 RAG Context:{RESET} {prompt[:500]}...")
            print(f"{GREEN}🤖 LLM Answer:{RESET} {answer}")
            print(f"{CYAN}⏱️ Timing:{RESET} Retrieval: {BOLD}{retrieval_time:.2f}s{RESET}, LLM: {BOLD}{llm_time:.2f}s{RESET}")
            print("-" * 80)

        # Summary statistics
        total_batch_time = time.time() - batch_start
        avg_retrieval = total_retrieval_time / len(questions)
        avg_llm = total_llm_time / len(questions)
        print(f"\n{MAGENTA}📊 SUMMARY STATISTICS:{RESET}")
        print(f"{CYAN}Total processing time:{RESET} {BOLD}{total_batch_time:.2f}s{RESET}")
        print(f"{CYAN}Average retrieval time:{RESET} {BOLD}{avg_retrieval:.2f}s{RESET}")
        print(f"{CYAN}Average LLM time:{RESET} {BOLD}{avg_llm:.2f}s{RESET}")
        print(f"{CYAN}Total questions processed:{RESET} {BOLD}{len(questions)}{RESET}")

    conn.close()