import os
from langchain_community.document_loaders import JSONLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_community.llms import Ollama
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

def main():
    # ---- STEP 1: LOAD JSON DOCUMENTS ----
    DOCS_DIR = "./data"
    if not os.path.exists(DOCS_DIR):
        os.makedirs(DOCS_DIR)
        print(f"Created '{DOCS_DIR}' directory. Please add some JSON files there and rerun.")
        return

    print("⏳ Loading JSON documents...")
    
    # We look for all .json files in your data folder
    docs = []
    for file in os.listdir(DOCS_DIR):
        if file.endswith('.json'):
            file_path = os.path.join(DOCS_DIR, file)
            
            # jq_schema="." reads the entire JSON object textually. 
            # text_content=False treats the entire JSON structure as the text block.
            loader = JSONLoader(
                file_path=file_path,
                jq_schema=".",
                text_content=False
            )
            docs.extend(loader.load())
            
    print(f"✅ Loaded {len(docs)} JSON document structures.")

    if not docs:
        print("❌ No JSON documents found to process. Exiting.")
        return

    # ---- STEP 2: SPLIT TEXT INTO CHUNKS ----
    print("⏳ Splitting JSON data into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,       # Slightly smaller chunks prevent JSON key-value pairs from tearing
        chunk_overlap=150      
    )
    chunks = text_splitter.split_documents(docs)
    print(f"✅ Created {len(chunks)} data chunks.")

    # ---- STEP 3: EMBED & STORE LOCALLY ----
    print("⏳ Generating embeddings and saving to local database...")
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )
    print("✅ Vector database initialized and saved locally.")

    # ---- STEP 4: RETRIEVAL SETUP ----
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    # ---- STEP 5: GENERATION SETUP ----
    llm = Ollama(model="llama3")

    system_prompt = (
        "You are an emotional assistant helping people process their feelings you are just an advisor . Use the following snippets of retrieved JSON "
        "data to answer the user's question accurately. If you don't know the answer, say so & ask them to seek professional help.\n\n"
        "Retrieved Data:\n{context}"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)

    # ---- RUN A QUERY ----
    print("\n🤖 Local JSON RAG System Ready!")
    query = input("Ask a question about your JSON data: ")
    
    if query.strip():
        print("⏳ Analyzing data and generating answer...")
        response = rag_chain.invoke({"input": query})
        
        print("\n📊 ANSWER:")
        print(response["answer"])

if __name__ == "__main__":
    main()
