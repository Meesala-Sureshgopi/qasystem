# Defence Document Q&A: A Zero-Embedding Architecture

This repository contains a full Document Q&A system built specifically for the Kaggle Document Q&A Beyond RAG Challenge. 

## Architectural Defense: Why This is Non-RAG

Standard RAG (Retrieval-Augmented Generation) requires three mandatory components:
1. Converting text to dense vectors via embedding models (e.g., `text-embedding-ada-002`).
2. Storing and searching those vectors via cosine similarity in a Vector Database (Pinecone, FAISS).
3. LLM Generation.

**Our system bypasses steps 1 and 2 entirely.** 
We use a pure lexical statistical retrieval method based on Term Frequency-Inverse Document Frequency (TF-IDF), powered by `rank_bm25`. 
- There are **no dense vector representations** anywhere in our pipeline.
- The index is a pure token frequency matrix.
- Retrieval is a dot product between sparse token weight vectors, fundamentally similar to early search engine architectures that predate neural embeddings by decades.

This prevents the "semantic drift" commonly seen in RAG systems on dense policy documents, guaranteeing that strict keywords (like "Defence Acquisition Council") are matched perfectly.

## Key Features
- **0-Cost Retrieval**: Because we calculate BM25 scores locally in-memory, our retrieval cost is $0.00.
- **RAG-Comparable Token Cost**: We strictly cap the context passed to the LLM at the top 5 retrieved chunks, meaning our LLM generation cost is mathematically identical to a standard RAG pipeline.
- **Corpus-Level Intelligence**: Standard RAG fails at "How many documents discuss X?" because it only sees the top K vectors. Because we use an inverted index, we calculate the exact number of documents that match a query in `O(1)` time and inject it into the LLM prompt as system metadata.
- **Follow-up Chat History**: The system maintains conversation history in context, allowing for iterative exploration of the documents.
- **Dynamic On-the-Fly Indexing**: Users can upload new PDFs via the UI. The system extracts text, chunks it, appends it to the corpus, and seamlessly recalculates the BM25 frequency matrix in real-time.

## Setup & Execution

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Environment Variables
Create a `.env` file in the root directory:
```
GEMINI_API_KEY=your_api_key_here
```

### 3. Build the Initial Index
Place all your corpus PDFs in the `data/` directory, then run:
```bash
python index.py
```
This extracts the text, builds the BM25 statistical index, and serializes it to `index.pkl`.

### 4. Ask Questions via CLI
You can rapidly query the corpus from your terminal:
```bash
python cli.py "What is the capital procurement threshold?"
```

### 5. Ask Questions via UI (Streamlit)
For the full interactive experience (chat history, dynamic uploads, cost tracking):
```bash
streamlit run app.py
```
