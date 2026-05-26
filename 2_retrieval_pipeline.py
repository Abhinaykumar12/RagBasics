import os
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

# This must match the folder created during ingestion
persist_directory = 'db/chroma_db'


def retrieve_and_generate(query):
    # 1. Initialize the embedding model
    print('Retrieving documents...')
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    # 2. Re-connect to the existing database
    db = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings,
        collection_metadata={"hnsw:space": "cosine"}
    )


    retriever = db.as_retriever(search_kwargs={"k": 3})

    # 4. Execute the search
    print(f"Searching for context...")
    relevant_docs = retriever.invoke(query)

    if not relevant_docs:
        print("No relevant documents found in the database.")
        return

    # 5. Combine query and documents into a Prompt (Context Injection)
    # Using chr(10) to create new lines for each document found
    context_text = chr(10).join([f"- {doc.page_content}" for doc in relevant_docs])

    combined_input = (
        f"Based on the following documents, please answer this question: {query}\n\n"
        f"Documents:\n{context_text}\n\n"
        "Please provide a clear, helpful answer using ONLY the information from these documents. "
        "If the answer isn't in the documents, say you don't know."
    )

    # 6. Initialize the Local LLM (Generation)
    # Ensure you have run 'ollama pull llama3.2'
    model = ChatOllama(model="llama3.2")

    # 7. Define messages for the model
    messages = [
        SystemMessage(content="You are a helpful assistant that answers based strictly on provided text."),
        HumanMessage(content=combined_input),
    ]

    # 8. Get the final Answer
    print(f"\nUser Query: {query}")
    print("--- AI Response ---")
    response = model.invoke(messages)
    print(response.content)


def main():
    if not os.path.exists(persist_directory):
        print(f"Error: {persist_directory} not found. Did you run the ingestion script first?")
        return
    # 3. Set up the retriever
    # Why did Microsoft decide to acquire GitHub in 2018?
    # What two words were combined to create the original name "Micro-Soft"?
    # query = "What was the original name of Microsoft when it was first founded?"
    query ="What are the eligibility requirements to qualify for funding with LCF?"
    retrieve_and_generate(query)


if __name__ == "__main__":
    main()