import os
import json
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Custom lightweight wrapper for local Ollama API requests
import urllib.request
class LocalOllama:
    def __init__(self, model):
        self.model = model
        self.url = "http://localhost:11434/api/generate"
    
    def invoke(self, prompt):
        # Format strings correctly for standard LangChain string inputs
        prompt_text = str(prompt)
        data = json.dumps({"model": self.model, "prompt": prompt_text, "stream": False}).encode("utf-8")
        req = urllib.request.Request(self.url, data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req) as response:
                res = json.loads(response.read().decode("utf-8"))
                return res.get("response", "")
        except Exception as e:
            return f"Error connecting to Ollama: {e}. Is 'ollama serve' running?"

    def embed_documents(self, texts):
        embeddings = []
        for text in texts:
            embeddings.append(self._get_embedding(text))
        return embeddings

    def embed_query(self, text):
        return self._get_embedding(text)

    def _get_embedding(self, text):
        url = "http://localhost:11434/api/embeddings"
        data = json.dumps({"model": "nomic-embed-text", "prompt": text}).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req) as response:
                res = json.loads(response.read().decode("utf-8"))
                return res.get("embedding", [0.0] * 768)
        except:
            return [0.0] * 768

def main():
        # ---- STEP 1: LOAD JSON DOCUMENTS MANUALLY ----
    DOCS_DIR = "./data"
    if not os.path.exists(DOCS_DIR):
        os.makedirs(DOCS_DIR)
        print(f"Created '{DOCS_DIR}' directory. Please add some JSON files there and rerun.")
        return

    print("⏳ Loading JSON documents...")
    docs = []
    for file in os.listdir(DOCS_DIR):
        if file.endswith('.json'):
            file_path = os.path.join(DOCS_DIR, file)
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
                # Check if the JSON is a list of message objects
                if isinstance(data, list):
                    for item in data:
                        # Extract only the text inside the 'content' key
                        text_content = item.get("content", "").strip()
                        if text_content:
                            docs.append(Document(page_content=text_content, metadata={"source": file}))
                # If it's a single dictionary object rather than a list
                elif isinstance(data, dict):
                    text_content = data.get("content", "").strip()
                    if text_content:
                        docs.append(Document(page_content=text_content, metadata={"source": file}))
            
    print(f"✅ Loaded {len(docs)} clean text elements from JSON files.")


    # ---- STEP 2: SPLIT TEXT INTO CHUNKS ----
    print("⏳ Splitting JSON data into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    chunks = text_splitter.split_documents(docs)
    print(f"✅ Created {len(chunks)} data chunks.")

        # ---- STEP 3 & 4: SMART EMBED & STORE LOCALLY ----
    DB_DIR = "./chroma_db"
    local_models = LocalOllama(model="llama3")

    # Check if the database folder already exists on your machine
    if os.path.exists(DB_DIR) and os.listdir(DB_DIR):
        print("💾 Found existing local database. Loading vectors instantly...")
        # Load the existing database without recalculating embeddings
        vector_store = Chroma(
            persist_directory=DB_DIR,
            embedding_function=local_models
        )
    else:
        print("⏳ Local database not found. Generating new embeddings (this happens once)...")
        # Create the database from scratch only on the first run
        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=local_models,
            persist_directory=DB_DIR
        )
        print("✅ Vector database initialized and saved locally.")

    # Configure the retriever to act as a semantic search engine
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})


    # ---- STEP 5: PROMPT SETUP ----
    system_prompt = (
        "You are a helpful assistant. Use the following retrieved data context "
        "to answer the user's question accurately. If you do not know the answer "
        "based on the context, say so.\n\n"
        "Retrieved Data:\n{context}"
    )

    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    # ---- STEP 6: MODERN LCEL CHAIN RAG RUNNABLE ----
    def format_docs(docs_list):
        return "\n\n".join(doc.page_content for doc in docs_list)

    # Building the chain using LangChain Expression Language (LCEL)
    rag_chain = (
        {"context": retriever | format_docs, "input": RunnablePassthrough()}
        | prompt
        | local_models.invoke
        | StrOutputParser()
    )

        # ---- RUN A QUERY (IN A CONTINUOUS LOOP) ----
    print("\n🤖 Local JSON RAG System Ready!")
    print("Type your question and press Enter. (Type 'exit' or 'quit' to stop the script)\n")
    
    while True:
        query = input("💬 Ask a question about your JSON data: ")
        
        # Check if the user wants to leave the program
        if query.strip().lower() in ['exit', 'quit']:
            print("👋 Exiting the RAG system. Goodbye!")
            break
            
        if query.strip():
            print("⏳ Analyzing data and generating answer...")
            response = rag_chain.invoke(query)
            
            print("\n📊 ANSWER:")
            print(response)
            print("-" * 50 + "\n") # Prints a divider line between questions


if __name__ == "__main__":
    main()
