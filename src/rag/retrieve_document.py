
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


# 1. Locate the saved FAISS vector store
vector_dir = Path("vector_store")

# 2. Initialize the same embedding model used during indexing
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

# 3. Load the saved FAISS vector store
vector_store = FAISS.load_local(
    str(vector_dir),
    embeddings,
    allow_dangerous_deserialization=True
)


query = "How can I open an account on Paystack and what are the requirements for opening an account?"




retrieved_docs = vector_store.max_marginal_relevance_search(
    query,
    k=6,
    fetch_k=30,
    lambda_mult=0.7
)

print("\n========== MMR RETRIEVAL RESULTS ==========")

for i, doc in enumerate(retrieved_docs, start=1):

    print(f"\nRESULT {i}")
    print(f"Source: {doc.metadata.get('source')}")
    print(f"Page: {doc.metadata.get('page')}")
    print(f"Content:\n{doc.page_content[:700]}")