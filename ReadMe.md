# Local JSON RAG System 🤖
Sakhi is like a personal emotional support for people in need and strugggling to find friends to share with. The idea is to help people deal with their emotions positively moreover preventing anyone taking extreme or wrong step.

This project is a private, local **Retrieval-Augmented Generation (RAG)** application. 

## Features
- Manually parses local `.json` file conversation data logs.
- Stores secure math embeddings locally using a **Chroma Vector DB**.
- Completely free and offline Q&A using **Ollama** (`llama3` and `nomic-embed-text`).

## How to Run
1. Install dependencies: `pip install langchain langchain-chroma`
2. Make sure Ollama is running (`ollama serve`).
3. Run the script: `python main.py`


## Proper code....
import os
from langchain_community.document_loaders import JSONLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_community.llms import Ollama
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

>> These are all the libraries needed for this particular project.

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

>>This step loads the JSON documents from your hard drive into your local Python program's memory to prepare them for the database.

# ---- STEP 2: SPLIT TEXT INTO CHUNKS ----
    print("⏳ Splitting JSON data into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,       # Slightly smaller chunks prevent JSON key-value pairs from tearing
        chunk_overlap=150      
    )
    chunks = text_splitter.split_documents(docs)
    print(f"✅ Created {len(chunks)} data chunks.")

>>LLMs (like your local llama3 model) have a strict physical limit on how much text they can process at one time. This is called a Context Window. By breaking text into 800-character pieces, your Chroma database can index very specific ideas.That's why chuncking of text is done.

 # ---- STEP 3: EMBED & STORE LOCALLY ----
    print("⏳ Generating embeddings and saving to local database...")
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )
    print("✅ Vector database initialized and saved locally.")

>>This steps involves genration of embeddings and storing them to vector database(Chroma). Words with similar semantic meaning are stored closer together in the vector space.

# ---- STEP 4: RETRIEVAL SETUP ----
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

>>this step retrieves the 3 most relevant piece of information are extracted.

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
