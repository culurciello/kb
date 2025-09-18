# RAG Knowledge Base

A two-part Retrieval-Augmented Generation (RAG) system that processes documents and answers questions using semantic search and LLM integration.

## Files

### 1. `ingest.py` - Document Processing
Handles document ingestion, chunking, and embedding generation.

**Features:**
- Processes `.txt` and `.pdf` files from `./docs/` directory
- Creates semantic embeddings using HuggingFace transformers
- Stores metadata in SQLite database
- Saves embeddings as numpy arrays for fast retrieval
- Colorized output with timing information

**Usage:**
```bash
# First-time ingestion
python ingest.py

# Force re-ingestion (overwrites existing data)
python ingest.py --force
```

### 2. `query.py` - Question & Answer
Performs semantic search and generates answers using an LLM.

**Features:**
- Loads pre-computed embeddings for fast startup
- Cosine similarity search for relevant chunks
- Integration with Ollama for answer generation
- Interactive mode for real-time Q&A
- Batch processing with performance metrics
- Colorized output with detailed timing

**Usage:**
```bash
# Run predefined test questions
python query.py

# Interactive mode
python query.py --interactive
python query.py -i
```

## Setup

1. **Install dependencies:**
   ```bash
   pip install torch transformers numpy sqlite3 tqdm PyPDF2 requests
   ```

2. **Set up Ollama:**
   - Install Ollama: https://ollama.ai
   - Pull a model: `ollama pull qwen3:0.6b`

3. **Add documents:**
   - Create a `docs/` directory
   - Add `.txt` or `.pdf` files

4. **Run the pipeline:**
   ```bash
   # Step 1: Process documents
   python ingest.py

   # Step 2: Ask questions
   python query.py
   ```

## Configuration

Both scripts share these configuration options (edit at the top of each file):

- `EMBED_MODEL`: HuggingFace embedding model
- `OLLAMA_MODEL`: Ollama model for answer generation
- `CHUNK_TOKENS`: Size of text chunks (tokens)
- `CHUNK_OVERLAP`: Overlap between chunks
- `BATCH_SIZE`: Embedding batch size

## Output

### Document Ingestion
- 🔄 Processing status for each document
- ✓ Completion time per document
- 💾 Total embeddings saved
- ✅ Overall processing time

### Question Processing
- ❓ Each question with numbering
- 📄 Retrieved context preview
- 🤖 LLM-generated answers
- ⏱️ Individual timing (retrieval + LLM)
- 📊 Summary statistics

## Architecture

```
docs/ (input files)
    ↓
ingest.py → embeddings.npy + docs.db
    ↓
query.py → Ollama LLM → answers
```

The system uses:
- **SQLite** for metadata and chunk storage
- **NumPy** for fast vector operations
- **HuggingFace Transformers** for embeddings
- **Ollama** for answer generation
- **Cosine similarity** for semantic search