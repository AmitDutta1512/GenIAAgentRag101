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

# STEP 7 — RAG chain
#rag_chain = create_retrieval_chain.from_chain_type(
#    llm=llm,
#    retriever=retriever,
#    chain_type="stuff"
#)


# STEP 8 — Agent loop
while True:

    question = input("Ask: ")

    if question == "exit":
        break

    response = rag_chain.invoke({"input": question})

# To see just the final answer:
    print(response["answer"])
    print(response)