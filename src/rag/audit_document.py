# import Library
from pathlib import Path
from collections import defaultdict
import hashlib

from langchain_community.document_loaders import PyMuPDFLoader

# Locate the data folder
DATA_DIR = Path("data")

#  Find all PDF files
pdf_files = list(DATA_DIR.glob("*.pdf"))

#  Store file hashes to identify duplicates
file_hashes = defaultdict(list)

#  Store files with extraction problems
problem_files = []

print("Starting document audit...\n")

#  Inspect every PDF
for pdf in pdf_files:
    print(f"Checking: {pdf.name}")

    # Generate a unique hash for the PDF
    file_hash = hashlib.sha256(pdf.read_bytes()).hexdigest()
    file_hashes[file_hash].append(pdf.name)

    # Extract text from the PDF
    try:
        loader = PyMuPDFLoader(str(pdf))
        documents = loader.load()

        # Identify pages with no extracted text
        empty_pages = [
            doc.metadata.get("page", "Unknown")
            for doc in documents
            if not doc.page_content.strip()
        ]

        if not documents or empty_pages:
            problem_files.append(pdf.name)

            if empty_pages:
                print(f"  Empty pages: {empty_pages}")

    except Exception as error:
        problem_files.append(pdf.name)
        print(f"  Error: {error}")

# 6. Identify exact duplicate files
duplicates = {
    digest: names
    for digest, names in file_hashes.items()
    if len(names) > 1
}

# 7. Display the audit report
print("\n========== DOCUMENT AUDIT REPORT ==========")

print(f"Total PDF files: {len(pdf_files)}")
print(f"Exact duplicate groups: {len(duplicates)}")

for names in duplicates.values():
    print("\nPossible exact duplicates:")
    for name in names:
        print(f" - {name}")

print(f"\nFiles with extraction problems: {len(problem_files)}")

for name in problem_files:
    print(f" - {name}")

print("\nDocument audit completed!")
