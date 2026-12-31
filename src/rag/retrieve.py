
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever

# Load the saved FAISS vector store
vector_dir = Path("vector_store")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

vector_store = FAISS.load_local(
    str(vector_dir),
    embeddings,
    allow_dangerous_deserialization=True
)

# Retrieve all documents stored in the FAISS index
documents = list(vector_store.docstore._dict.values())

# Create the BM25 retriever
bm25_retriever = BM25Retriever.from_documents(
    documents=documents,
    k=4
)

# Create the FAISS retriever
faiss_retriever = vector_store.as_retriever(
    search_kwargs={"k": 4}
)

# Combine both retrievers
ensemble_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, faiss_retriever],
    weweights=[0.6, 0.4]
)

# Test hybrid retrieval
query = (
    "How can i open account on paystack and what are the requirements for opening an account?"
)

retrieved_docs = ensemble_retriever.invoke(query)

print("\n========== HYBRID RETRIEVAL RESULTS ==========")

for i, doc in enumerate(retrieved_docs, start=1):
    print(f"\nRESULT {i}")
    print(f"Source: {doc.metadata.get('source')}")
    print(f"Page: {doc.metadata.get('page')}")
    print(f"Content:\n{doc.page_content[:700]}")
