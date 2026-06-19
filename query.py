import os
import pickle
from dataclasses import dataclass
from src.config import INDEX_PATH, TOP_K_RETRIEVAL, TOP_K_RERANK, GEMINI_MODEL
from google import genai
from google.genai import types
import __main__

@dataclass
class Chunk:
    doc_name: str
    page_num: int
    start_char: int
    text: str
    tokens: int

__main__.Chunk = Chunk

class QASystem:
    def __init__(self):
        with open(INDEX_PATH, 'rb') as f:
            data = pickle.load(f)
            self.bm25 = data['bm25']
            self.chunks = data['chunks']
        # Assumes GEMINI_API_KEY is in env or loaded by dotenv
        self.client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
        self.fallback_models = ["Gemma 4 31B", "Gemma 4 26B"]

    def add_document(self, pdf_path: str) -> int:
        """
        Dynamically extracts text from a new PDF, chunks it, appends to the corpus, 
        and recalculates the BM25 index on the fly.
        
        Args:
            pdf_path: Absolute path to the PDF file to index.
            
        Returns:
            int: The number of new chunks added to the index.
        """
        from index import extract_chunks_from_pdf
        from rank_bm25 import BM25Okapi
        from src.config import BM25_K1, BM25_B
        
        new_chunks = extract_chunks_from_pdf(pdf_path)
        self.chunks.extend(new_chunks)
        
        # Rebuild bm25
        tokenized_corpus = [chunk.text.lower().split() for chunk in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus, k1=BM25_K1, b=BM25_B)
        
        # Save back to disk
        with open(INDEX_PATH, 'wb') as f:
            pickle.dump({'bm25': self.bm25, 'chunks': self.chunks}, f)
            
        return len(new_chunks)

    def answer_question(self, question: str, chat_history: list = None) -> dict:
        """
        Retrieves relevant chunks using BM25, calculates corpus-level metadata, 
        and generates an LLM response based strictly on the retrieved chunks.
        
        Args:
            question: The user's policy query.
            chat_history: Optional list of dictionaries representing previous conversation.
            
        Returns:
            dict: Containing the 'answer', 'usage' metrics, and 'sources' cited.
        """
        # 1. BM25 Retrieval (Zero API cost)
        tokenized_query = question.lower().split()
        doc_scores = self.bm25.get_scores(tokenized_query)
        
        # Get top-K indices
        top_k_indices = sorted(range(len(doc_scores)), key=lambda i: doc_scores[i], reverse=True)[:TOP_K_RETRIEVAL]
        retrieved_chunks = [self.chunks[i] for i in top_k_indices]
        
        # Calculate corpus-wide metrics for counting questions
        matched_chunks = [i for i, score in enumerate(doc_scores) if score > 0]
        total_matched_chunks = len(matched_chunks)
        unique_docs = set(self.chunks[i].doc_name for i in matched_chunks)
        total_unique_docs = len(unique_docs)
        
        context_parts = []
        for i, c in enumerate(retrieved_chunks[:TOP_K_RERANK]):
            context_parts.append(f"--- Document: {c.doc_name}, Page: {c.page_num} ---\n{c.text}")
        
        context_str = "\n\n".join(context_parts)
        
        chat_history_str = ""
        if chat_history:
            chat_history_str = "Conversation History:\n"
            for msg in chat_history[-3:]: # last 3 messages for context
                chat_history_str += f"{msg['role'].capitalize()}: {msg['content']}\n"
            chat_history_str += "\n"
        
        prompt = f"""You are a helpful assistant answering policy questions based on provided documents.
        
System Metadata (For answering corpus-wide counting questions):
The user's keywords matched a total of {total_matched_chunks} chunks across {total_unique_docs} unique documents in the entire corpus. Only the top {TOP_K_RERANK} most relevant chunks are provided below.

{chat_history_str}Context:
{context_str}

Question:
{question}

Instructions:
1. Answer the question using ONLY the provided Context and System Metadata.
2. If the context does not contain the answer, say exactly: "NOT FOUND: I cannot answer this based on the provided documents."
3. If you can answer, cite the Document name and Page number used.
"""
        
        response = None
        last_error = None
        for model_name in self.fallback_models:
            try:
                response = self.client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
                break # Success!
            except Exception as e:
                last_error = e
                continue
                
        if not response:
            raise Exception(f"All fallback models failed. Last error: {last_error}")
        
        return {
            "answer": response.text,
            "usage": {
                "prompt_tokens": response.usage_metadata.prompt_token_count if response.usage_metadata else 0,
                "candidates_tokens": response.usage_metadata.candidates_token_count if response.usage_metadata else 0,
                "total_tokens": response.usage_metadata.total_token_count if response.usage_metadata else 0
            },
            "sources": [{"doc": c.doc_name, "page": c.page_num} for c in retrieved_chunks[:TOP_K_RERANK]]
        }

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        q = " ".join(sys.argv[1:])
        sys_app = QASystem()
        res = sys_app.answer_question(q)
        print("\nAnswer:")
        print(res["answer"])
        print("\nSources:", res["sources"])
        print("Tokens Used:", res["usage"])
    else:
        print("Usage: python query.py 'Your question here'")
