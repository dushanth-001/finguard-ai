import shutil
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from src.advisor.rag import get_embeddings, CHROMA_DIR

docs = PyPDFDirectoryLoader("data/policies").load()
print(f"Loaded {len(docs)} pages")

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=80)
chunks = splitter.split_documents(docs)
print(f"Created {len(chunks)} chunks")

shutil.rmtree(CHROMA_DIR, ignore_errors=True)  # avoid duplicates on re-run
Chroma.from_documents(chunks, get_embeddings(), persist_directory=CHROMA_DIR)
print("Vector DB saved to", CHROMA_DIR)