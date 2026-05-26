import os

from langchain_chroma import Chroma
from langchain_community.document_loaders import TextLoader, DirectoryLoader, PyPDFLoader
from langchain_community.embeddings import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_documents(docs_path: str):
    if not os.path.exists(docs_path):
        raise FileNotFoundError(f"Path does not exist: {docs_path}")

    # Use use_multithreading=True for faster loading of many files
    loader = DirectoryLoader(
        path=docs_path,
        glob="*.txt",
        loader_cls=TextLoader,
        loader_kwargs={'encoding': 'utf-8'},
        show_progress=True,
        use_multithreading=True
    )

    # # Update glob to "*.pdf" and loader_cls to PyPDFLoader
    # loader = DirectoryLoader(
    #     path=docs_path,
    #     glob="*.pdf",
    #     loader_cls=PyPDFLoader,
    #     show_progress=True,
    #     use_multithreading=True
    # )

    documents = loader.load()
    print(f"\nSuccessfully loaded {len(documents)} document(s).")
    return documents


def split_documents(documents, chunk_size=500, chunk_overlap=10):
    print(f"Splitting into chunks of {chunk_size}...")

    # Recursive splitter is much smarter/faster for text
    # RecursiveCharacterTextSplitter will take list of separators while character text splitter will take one separator
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )

    chunks = text_splitter.split_documents(documents)

    if chunks:
        print(f"Created {len(chunks)} total chunks.")
        for i, chunk in enumerate(chunks[:3]):
            print(f"Chunk {i} | Source: {chunk.metadata.get('source')} | Length: {len(chunk.page_content)}")

    return chunks


def store_in_chroma(chunks, db_path="db/chroma_db"):
    print(f"Initializing Ollama Embeddings...")

    # ollama pull nomic-embed-text
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    print(f"Storing {len(chunks)} chunks in {db_path}...")

    # This creates the database and saves it to disk
    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=db_path
    )

    print("Database persisted successfully.")
    return vector_db
def main():
    docs_folder = "docs"
    if not os.path.exists(docs_folder):
        print(f"Error: Folder '{docs_folder}' not found.")
        return

    docs = load_documents(docs_path=docs_folder)
    chunks = split_documents(docs)
    store_in_chroma(chunks)

if __name__ == "__main__":
    main()