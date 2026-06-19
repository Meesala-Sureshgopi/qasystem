import os
import time
import csv
from tqdm import tqdm
from query import QASystem
from src.config import DATA_DIR, calculate_cost

def run_evaluation(num_samples=None):
    csv_path = os.path.join(DATA_DIR, "test.csv")
    
    questions = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            questions.append(row)
            
    if num_samples:
        questions = questions[:num_samples]
        
    qa_sys = QASystem()
    
    results = []
    total_tokens = 0
    total_time = 0
    
    for row in tqdm(questions):
        q = row['question']
        
        start_t = time.time()
        try:
            res = qa_sys.answer_question(q)
            ans = res['answer']
            tokens = res['usage']['total_tokens']
            sources = str(res['sources'])
        except Exception as e:
            ans = f"Error: {e}"
            tokens = 0
            sources = ""
            
        latency = time.time() - start_t
        
        results.append({
            "id": row['id'],
            "question": q,
            "answer": ans,
            "sources": sources,
            "tokens": tokens,
            "latency_sec": round(latency, 2),
            "cost_usd": calculate_cost(tokens)
        })
        
        total_tokens += tokens
        total_time += latency
        time.sleep(1)  # Respect rate limit
        
    # Write results using csv
    with open("evaluation_results.csv", 'w', encoding='utf-8', newline='') as f:
        if results:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
    
    print(f"\nEvaluation Complete!")
    print(f"Total Questions Evaluated: {len(results)}")
    print(f"Total Tokens Used: {total_tokens}")
    print(f"Average Latency: {round(total_time/max(len(results),1), 2)} sec/query")
    print(f"Estimated Total Cost: ${calculate_cost(total_tokens):.4f}")
    
    print(f"RAG Baseline Retrieval Cost: ~$0.0001 per query (vector DB read)")
    print(f"Our Retrieval Cost: $0.0000 (BM25 local)")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=10, help="Number of samples to evaluate")
    args = parser.parse_args()
    
    run_evaluation(num_samples=args.n)
