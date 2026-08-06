import os
import re
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_community.vectorstores import Chroma

# matches any of these patterns:
# "Chapter One", "Chapter 1", "Chapter Twenty-Five"
# "Prologue", "Epilogue"
# "CHAPTER ONE", "chapter one" (case insensitive)
CHAPTER_PATTERN = re.compile(
    r'^(prologue|epilogue|chapter\s+[\w-]+)',
    re.IGNORECASE | re.MULTILINE
)

def detect_chapter(text: str) -> str:
    match = CHAPTER_PATTERN.search(text.strip())
    if match:
        return match.group(0).strip().title()
    return None

def ingest(pdf_path: str, vectorstore_dir: str):
    print(f"Loading: {pdf_path}")
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()
    print(f"  → {len(docs)} pages")

    current_chapter = "Unknown"
    for doc in docs:
        detected = detect_chapter(doc.page_content)
        if detected:
            current_chapter = detected
            print(f"  Found: {current_chapter} on page {doc.metadata['page']}")
        doc.metadata["chapter"] = current_chapter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(docs)

    chapters_found = sorted(set(
        c.metadata.get("chapter") for c in chunks
    ))
    print(f"\nAll chapters tagged: {chapters_found}")

    embeddings = FastEmbedEmbeddings(
        model_name="BAAI/bge-small-en-v1.5"
    )
    Chroma.from_documents(
        chunks,
        embeddings,
        persist_directory=vectorstore_dir
    )
    print(f"✅ Saved to {vectorstore_dir}")