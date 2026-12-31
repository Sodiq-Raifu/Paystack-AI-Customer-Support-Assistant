
from pathlib import Path

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Locate the PDF folder
DATA_DIR = Path("data")

# Find all pdf files
pdf_files = list(DATA_DIR.glob("*.pdf"))

# Load all documents
all_documents = []

for pdf in pdf_files:
    loader = PyMuPDFLoader(str(pdf))
    documents = loader.load()
    all_documents.extend(documents)

# Initialize the text splitter 

text_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=0)

# Split documents into chunks
texts = text_splitter.split_documents(all_documents)

# 6. Display results
print(f"Total documents: {len(all_documents)}")
print(f"Total chunks: {len(texts)}")

print("\nFirst chunk:")
print(texts[0].page_content)

print("\nFirst chunk metadata:")
print(texts[0].metadata)
