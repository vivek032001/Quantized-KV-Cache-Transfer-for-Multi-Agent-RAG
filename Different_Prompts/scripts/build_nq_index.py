
import argparse
from pathlib import Path
from datasets import load_dataset
from src.retrieval.indexer import build_index

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000, help="Number of documents to index from NQ validation")
    ap.add_argument("--out", default="data/faiss_index")
    args = ap.parse_args()

    print(f"Loading NQ dataset...")
    ds = load_dataset("natural_questions", split=f"validation", trust_remote_code=True)
    
    passages = []
    for i in range(min(args.n, len(ds))):
        # NQ docs are HTML or long text. Here we just take the first part of the document if available
        # Actually, let's just take the question + first short answer as a 'passage' for demo purposes
        # or better, the 'document_text' if available.
        doc_text = ds[i]["document"]["context"] # This is usually the full page text
        passages.append(doc_text[:2000]) # Truncate to 2000 chars

    print(f"Building index with {len(passages)} passages...")
    build_index(passages, Path(args.out))
    print(f"Done.")

if __name__ == "__main__":
    main()
