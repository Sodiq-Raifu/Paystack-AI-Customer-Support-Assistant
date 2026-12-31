
from pathlib import Path

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings 

#  Locate the PDF folder
DATA_DIR = Path("data")

#  Find all PDF files
pdf_files = list(DATA_DIR.glob("*.pdf"))

#  Load all PDF documents
all_documents = []

for pdf in pdf_files:
    loader = PyMuPDFLoader(str(pdf))
    documents = loader.load()
    all_documents.extend(documents)

#  Split documents into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,chunk_overlap=200)

texts = text_splitter.split_documents(all_documents)


#  Extract text from the chunks
chunk_texts = [doc.page_content for doc in texts]

#  Generate embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True})

# Generate embeddings for the chunked texts
vectors = embeddings.embed_documents(chunk_texts)

# 8. Display results
print("\n EMBEDDING REPORT ")
print(f"Total chunks: {len(texts)}")
print(f"Embedding shape: ({len(vectors)}, {len(vectors[0])})")
print(f"First embedding: {vectors[0]}")
print(f"Vector dimensions: {len(vectors[0])}")