import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.rag.rag_engine import RAGEngine

def build():
    print("Building RAG Index...")
    rag = RAGEngine()
    rag.build_index()
    print("RAG Index build complete.")

if __name__ == "__main__":
    build()
