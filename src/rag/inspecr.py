
from pathlib import Path
from langchain_community.document_loaders import PyMuPDFLoader

# Locate the Dedicated Virtual Accounts PDF
data_dir = Path("data")

pdf_files = list(data_dir.glob("Dedicated Virtual Accounts*.pdf"))

if not pdf_files:
    print("PDF not found.")
else:
    loader = PyMuPDFLoader(str(pdf_files[0]))
    documents = loader.load()

    print(f"Total pages: {len(documents)}")

    # Inspect selected pages
    for doc in documents[:4]:
        print("\n" + "=" * 70)
        print(f"PAGE: {doc.metadata.get('page')}")
        print(f"CONTENT LENGTH: {len(doc.page_content)}")
        print("=" * 70)
        print(doc.page_content[:2000])
