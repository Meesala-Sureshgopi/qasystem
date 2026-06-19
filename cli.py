import argparse
from query import QASystem

def main():
    parser = argparse.ArgumentParser(description="Query the Defence Q&A System via CLI")
    parser.add_argument("question", type=str, help="The policy question to ask.")
    args = parser.parse_args()

    print(f"Loading system...\n")
    qa = QASystem()
    
    print(f"Querying: '{args.question}'\n")
    result = qa.answer_question(args.question)
    
    print("\n--- Answer ---")
    print(result['answer'])
    
    print("\n--- Sources Cited ---")
    for s in result['sources']:
        print(f"Document: {s['doc']} | Page: {s['page']}")
        
    print("\n--- Usage Metrics ---")
    print(f"Tokens Used: {result['usage']['total_tokens']}")

if __name__ == "__main__":
    main()
