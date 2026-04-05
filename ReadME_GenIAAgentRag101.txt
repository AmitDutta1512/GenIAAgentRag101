A simple RAG agent that:

User asks question
→ Agent searches documents
→ Retrieves relevant chunks
→ LLM answers using context

Architecture: This is the standard RAG architecture used in enterprises.

Documents (PDF/TXT)
        ↓
Loader
        ↓
Chunking
        ↓
Embeddings
        ↓
Vector DB (Chroma)
        ↓
Retriever
        ↓
LLM (Ollama)
        ↓
Answer



1. All local + free softwares we will use

LLM → Ollama (Llama3.2)
Framework → LangChain
Vector DB → ChromaDB
Embeddings → Ollama embeddings
Language → Python

2. All local + free:

LLM → Ollama (Llama3.2)
Framework → LangChain
Vector DB → ChromaDB
Embeddings → Ollama embeddings
Language → Python


 RAG needs embeddings.

Run:

ollama pull nomic-embed-text


Project structure (important habit)

Create:

rag-agent/
│
├── documents/
│     company.txt
│
├── rag_agent.py
│
└── requirements.txt

Put any learning text inside:

company.txt example:  

Company ABC was founded in 2010.
The CEO is John Smith.
The company focuses on AI and cloud solutions.
Revenue is 10 million dollars.



4 — Build your first RAG agent

Create:

rag_agent.py



from langchain_ollama import OllamaLLM
from langchain_ollama import OllamaEmbeddings

from langchain_community.document_loaders import TextLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

from langchain_classic.chains import create_retrieval_chain

from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
# Keep your other core imports
from langchain_core.prompts import ChatPromptTemplate

# STEP 1 — Load document
loader = TextLoader("documents/company.txt")

docs = loader.load()


# STEP 2 — Split into chunks
splitter = RecursiveCharacterTextSplitter(

    chunk_size=500,
    chunk_overlap=50

)

chunks = splitter.split_documents(docs)


# STEP 3 — Create embeddings
embeddings = OllamaEmbeddings(

    model="nomic-embed-text"

)


# STEP 4 — Store in vector DB
vector_db = Chroma.from_documents(

    chunks,
    embeddings,

    persist_directory="./vectordb"

)


# STEP 5 — Create retriever
retriever = vector_db.as_retriever()


# STEP 6 — LLM
llm = OllamaLLM(

    model="llama3.2:3b"

)

prompt = ChatPromptTemplate.from_template("""
Answer the following question based only on the provided context:
<context>
{context}
</context>
Question: {input}
""")

# 2. Create the Document Chain (The "Action" part)
# This replaces the old "chain_type='stuff'" argument
combine_docs_chain = create_stuff_documents_chain(llm, prompt)

# 3. Create the Final Retrieval Chain
# 'retriever' is your initialized vector store retriever
rag_chain = create_retrieval_chain(retriever, combine_docs_chain)




# STEP 8 — Agent loop
while True:

    question = input("Ask: ")

    if question == "exit":
        break

    response = rag_chain.invoke({"input": question})

# To see just the final answer:
    print(response["answer"])
    print(response)



Step 5 — Run it

Run:

python rag_agent.py




Ask:

Who is CEO?
When founded?
What company does?

You now have a working RAG.





Below is the step by step explanation of the code 



Imports


from langchain_ollama import OllamaLLM, OllamaEmbeddings

OllamaLLM: Wrapper for running LLMs locally via Ollama
OllamaEmbeddings: Wrapper for local embedding mNew LangChain API replacing older RetrievalQA and chain_type="stuff"
Explicit, modular chain building


from langchain_community.document_loaders import TextLoader

Loads plain text files into LangChain Document objects


from langchain_text_splitters import RecursiveCharacterTextSplitter

Breaks big documents into overlapping chunks
“Recursive” means it tries to split nicely on paragraphs/sentences first


from langchain_community.vectorstores import Chroma

Vector database
Stores embeddings and performs similarity search



from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

New LangChain API replacing older RetrievalQA and chain_type="stuff"
Explicit, modular chain building


from langchain_core.prompts import ChatPromptTemplate

Template for formatting the prompt sent to the LLM




STEP 1 :

STEP 1 — Load Document
Pythonloader = TextLoader("documents/company.txt")docs = loader.load()
What happens:

Reads company.txt
Wraps it into a list of Document objects

Each document contains:

page_content: the text
metadata: file info, source, etc.


STEP 2 

Split into Chunks

Pythonsplitter = RecursiveCharacterTextSplitter(    chunk_size=500,    chunk_overlap=50)chunks = splitter.split_documents(docs)
Why chunking is required:

LLMs and embeddings work better on smaller pieces
Prevents context window overflow
Enables accurate retrieval

Meaning of parameters:

chunk_size=500: each chunk ≈ 500 characters
chunk_overlap=50: neighboring chunks share 50 characters

Output:
[chunk1, chunk2, chunk3, ...]


STEP 3 :

 — Create Embeddings
Pythonembeddings = OllamaEmbeddings(    model="nomic-embed-text")
What this does:

Converts text → numerical vectors
Uses a local embedding model
Same embedding model must be used for:

Adding documents
Querying documents



Output per chunk:
[0.021, -0.44, 0.891, ...]

STEP 4 — Store in Vector Database
Pythonvector_db = Chroma.from_documents(    chunks,    embeddings,    persist_directory="./vectordb")
What happens:

Embeds every chunk
Stores vectors + text in Chroma
Saves on disk (./vectordb)


Why persistence matters:

You don’t need to re‑embed documents on every run


STEP 5 — Create Retriever
Pythonretriever = vector_db.as_retriever()
What a retriever does:

Takes a question
Converts it into an embedding
Performs similarity search in Chroma
Returns the top matching chunks

Output:
[List of relevant Document chunks]



STEP 6 — Initialize LLM

Pythonllm = OllamaLLM(    model="llama3.2:3b")

Local LLM served by Ollama
Used for answer generation, not retrieval


Prompt Template
Pythonprompt = ChatPromptTemplate.from_template("""Answer the following question based only on the provided context:<context>{context}</context>Question: {input}""")
Important things here:

{context} → retrieved chunks go here
{input} → user question
Explicitly restricts model to document‑only answers

This is what prevents hallucinations.


STEP 7 — Create Chains



Create Chains
1. Combine Documents Chain
Pythoncombine_docs_chain = create_stuff_documents_chain(llm, prompt)
“Stuff” strategy:

Takes all retrieved chunks
“Stuffs” them into the prompt as {context}
Sends one request to the LLM


Retrieval Chain
Pythonrag_chain = create_retrieval_chain(retriever, combine_docs_chain)
This chain does:

Take user input
Retrieve relevant chunks
Insert chunks into prompt
Call LLM
Return structured response

Output structure:
Python{  "input": "...",  "context": [...],  "answer": "..."}


STEP 8 — Agent Loop (Interactive Q&A)
Python while True:    question = input("Ask: ")    if question == "exit":        break    response = rag_chain.invoke({"input": question})    print(response["answer"])
What happens per question:

User types a question
Retriever finds relevant chunks
LLM answers based on those chunks
Final answer printed


Why response["answer"] works
LangChain’s retrieval chain standardizes output:
Pythonresponse = {  "answer": "...",  "context": [...],  "input": "..."}




Summary :
============

company.txt
    ↓
TextLoader
    ↓
Text Splitter
    ↓
Embeddings
    ↓
Vector DB (Chroma)
    ↓
Retriever
    ↓
Prompt + Context
    ↓
LLM (Llama 3)
    ↓
Answer

