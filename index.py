import os
import glob
import pickle
from dataclasses import dataclass
from typing import List
import pdfplumber
from rank_bm25 import BM25Okapi
from tqdm import tqdm
from src.config import DATA_DIR, INDEX_PATH, CHUNK_SIZE, CHUNK_OVERLAP, BM25_K1, BM25_B

@dataclass
class Chunk:
    doc_name: str
    page_num: int
    start_char: int
    text: str
    tokens: int  # Approximate, assuming 4 chars per token

def extract_chunks_from_pdf(pdf_path: str) -> List[Chunk]:
    chunks = []
    doc_name = os.path.basename(pdf_path)
    
    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            text = page.extract_text()
            if not text:
                continue
            
            # Simple chunking with overlap
            start = 0
            while start < len(text):
                end = start + CHUNK_SIZE
                chunk_text = text[start:end]
                chunks.append(Chunk(
                    doc_name=doc_name,
                    page_num=page_num,
                    start_char=start,
                    text=chunk_text.strip(),
                    tokens=len(chunk_text) // 4
                ))
                start += (CHUNK_SIZE - CHUNK_OVERLAP)
                
    return chunks

def build_index():
    pdf_files = glob.glob(os.path.join(DATA_DIR, "*.pdf"))
    all_chunks = []
    
    print("Extracting text and chunking...")
    for pdf_file in tqdm(pdf_files):
        all_chunks.extend(extract_chunks_from_pdf(pdf_file))
        
    print(f"Total chunks created: {len(all_chunks)}")
    
    print("Building BM25 index...")
    # Tokenize by simple split for BM25
    tokenized_corpus = [chunk.text.lower().split() for chunk in all_chunks]
    
    bm25 = BM25Okapi(tokenized_corpus, k1=BM25_K1, b=BM25_B)
    
    print(f"Saving index to {INDEX_PATH}...")
    with open(INDEX_PATH, 'wb') as f:
        pickle.dump({'bm25': bm25, 'chunks': all_chunks}, f)
        
    print("Indexing complete.")

if __name__ == "__main__":
    build_index()
