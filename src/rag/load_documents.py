# import libraries
from pathlib import Path
import os
from langchain_community.document_loaders import PyMuPDFLoader


#  Locate the data folder
DATA_DIR = Path("data")

#  Find all PDF files automatically
pdf_files = list(DATA_DIR.glob("*.pdf"))

# 3. Store all extracted documents
all_documents = []

# 4. Load every PDF
for pdf in pdf_files:
    print(f"Loading: {pdf.name}")

    loader = PyMuPDFLoader(str(pdf))
    documents = loader.load()

    all_documents.extend(documents)

# 5. Display loading results
print("\nLoading completed!")
print(f"Total PDF files: {len(pdf_files)}")
print(f"Total pages loaded: {len(all_documents)}")

# 6. Preview extracted text
if all_documents:
    print("\nFirst document preview:")
    print(all_documents[0].page_content[:500])
