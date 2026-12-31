
from pathlib import Path

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


#  Locate the PDF directory
data_dir = Path("data")

#  Find all PDF files
pdf_files = list(data_dir.glob("*.pdf"))

# Load all PDF documents
all_documents = []

for pdf in pdf_files:
    loader = PyMuPDFLoader(str(pdf))
    documents = loader.load()
    all_documents.extend(documents)

#  Split documents into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(all_documents)

#  Initialize the embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

#  Create the FAISS vector store
vector_store = FAISS.from_documents(documents=chunks, embedding=embeddings)

# Create a directory for the vector store
vector_dir = Path("vector_store")
vector_dir.mkdir(parents=True, exist_ok=True)

#  Save the vector store locally
vector_store.save_local(str(vector_dir))

#  Display results
print("\n FAISS VECTOR STORE RESULTS ")
print(f"Total PDF files: {len(pdf_files)}")
print(f"Total documents/pages: {len(all_documents)}")
print(f"Total chunks indexed: {vector_store.index.ntotal}")
print(f"Vector dimensions: {vector_store.index.d}")
print(f"Vector store location: {vector_dir.resolve()}")
