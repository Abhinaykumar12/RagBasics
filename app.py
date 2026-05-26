import json
import os
import sys
from typing import List

from langchain_ollama import ChatOllama, OllamaEmbeddings
from unstructured.chunking.title import chunk_by_title

from BasicRag.ingestion_pipeline import store_in_chroma
from BasicRag.retrieval_pipeline import retrieve_and_generate
from MultiModelRag.doc_partition import partition_document
from MultiModelRag.doc_summary import summarise_chunks

# 1. FORCE Python to look into your specific Tesseract folder for the binary
TESSERACT_PATH = r"C:\Users\AbhinayKumar\AppData\Local\Programs\Tesseract-OCR"
os.environ["PATH"] = TESSERACT_PATH + os.pathsep + os.environ["PATH"]

# 2. Force install 'unstructured-pytesseract' on the fly if it keeps missing
try:
    import unstructured_pytesseract
except ModuleNotFoundError:
    print("⚠️ 'unstructured-pytesseract' not found in this environment. Attempting install...")
    import subprocess

    subprocess.check_call([sys.executable, "-m", "pip", "install", "unstructured-pytesseract", "pytesseract"])

# 3. Clean imports after environment routing is secured
from unstructured.partition.pdf import partition_pdf
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv


def create_chunks_by_title(elements):
    """Create intelligent chunks using title-based strategy"""
    print("🔨 Creating smart chunks...")

    chunks = chunk_by_title(
        elements,  # The parsed PDF elements from previous step
        max_characters=3000,  # Hard limit - never exceed 3000 characters per chunk
        new_after_n_chars=2400,  # Try to start a new chunk after 2400 characters
        combine_text_under_n_chars=500  # Merge tiny chunks under 500 chars with neighbors
    )

    print(f"✅ Created {len(chunks)} chunks")
    return chunks




def export_chunks_to_json(chunks, filename="chunks_export.json"):
    """Export processed chunks to clean JSON format"""
    export_data = []

    for i, doc in enumerate(chunks):
        chunk_data = {
            "chunk_id": i + 1,
            "enhanced_content": doc.page_content,
            "metadata": {
                "original_content": json.loads(doc.metadata.get("original_content", "{}"))
            }
        }
        export_data.append(chunk_data)

    # Save to file
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(export_data, f, indent=2, ensure_ascii=False)

    print(f"✅ Exported {len(export_data)} chunks to {filename}")
    return export_data


#
# def create_vector_store(documents, persist_directory="db/chroma_db"):
#     """Create and persist ChromaDB vector store"""
#     print("🔮 Creating embeddings and storing in ChromaDB...")
#
#     embedding_model = OllamaEmbeddings(model="nomic-embed-text")
#
#     # Create ChromaDB vector store
#     print("--- Creating vector store ---")
#     vectorstore = Chroma.from_documents(
#         documents=documents,
#         embedding=embedding_model,
#         persist_directory=persist_directory,
#         collection_metadata={"hnsw:space": "cosine"}
#     )
#     print("--- Finished creating vector store ---")
#
#     print(f"✅ Vector store created and saved to {persist_directory}")
#     return vectorstore


def generate_final_answer(chunks, query):
    """Generate final answer using multimodal content"""

    try:
        # Initialize LLM (needs vision model for images)
        llm = ChatOllama(model="llama3.2")

        # Build the text prompt
        prompt_text = f"""Based on the following documents, please answer this question: {query}

CONTENT TO ANALYZE:
"""

        for i, chunk in enumerate(chunks):
            prompt_text += f"--- Document {i + 1} ---\n"

            if "original_content" in chunk.metadata:
                original_data = json.loads(chunk.metadata["original_content"])

                # Add raw text
                raw_text = original_data.get("raw_text", "")
                if raw_text:
                    prompt_text += f"TEXT:\n{raw_text}\n\n"

                # Add tables as HTML
                tables_html = original_data.get("tables_html", [])
                if tables_html:
                    prompt_text += "TABLES:\n"
                    for j, table in enumerate(tables_html):
                        prompt_text += f"Table {j + 1}:\n{table}\n\n"

            prompt_text += "\n"

        prompt_text += """
Please provide a clear, comprehensive answer using the text, tables, and images above. If the documents don't contain sufficient information to answer the question, say "I don't have enough information to answer that question based on the provided documents."

ANSWER:"""

        # Build message content starting with text
        message_content = [{"type": "text", "text": prompt_text}]

        # Add all images from all chunks
        for chunk in chunks:
            if "original_content" in chunk.metadata:
                original_data = json.loads(chunk.metadata["original_content"])
                images_base64 = original_data.get("images_base64", [])

                for image_base64 in images_base64:
                    message_content.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}
                    })

        # Send to AI and get response
        message = HumanMessage(content=message_content)
        response = llm.invoke([message])

        return response.content

    except Exception as e:
        print(f"❌ Answer generation failed: {e}")
        return "Sorry, I encountered an error while generating the answer."


def main():
    # Wrap in a try-except block to safely see any real structural errors
    try:
        # elements= partition_document(file_path="multiDocs/attention-is-all-you-need.pdf")
        elements = partition_document(file_path="multiDocs/Bank-9-25-8706.pdf")
        chunks = create_chunks_by_title(elements)
        #
        summarised_chunks = summarise_chunks(chunks)
        export_chunks_to_json(chunks=summarised_chunks)
        db = store_in_chroma(summarised_chunks)
        # print("🎉 Pipeline completed successfully!")
        #  query = "How many attention heads does the Transformer use, and what is the dimension of each head? "
        query = "What was the total dollar amount of all withdrawals and debits processed during September 2025?"
        #  # retriever = db.as_retriever(search_kwargs={"k": 3})
        #  # chunks = retriever.invoke(query)
        retrieve_and_generate(query)
    except Exception as e:
        print(f"❌ Execution failed: {e}")


if __name__ == "__main__":
    main()
