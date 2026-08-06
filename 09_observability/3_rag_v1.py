# pip install -U langchain langchain-openai langchain-community faiss-cpu pypdf python-dotenv

import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

from langfuse import get_client
from langfuse.langchain import CallbackHandler

load_dotenv()  # expects OPENAI_API_KEY in .env

# ************************** Observability *******************************
# Initialise langfuse clinet
langfuse = get_client()

# Initialiase langfuse CallbackHandler for langchain (tracing)
langfuse_handler = CallbackHandler()
# ***********************************************************************

current_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(current_dir, "islr.pdf")

print(file_path)

# 1) Load PDF
loader = PyPDFLoader(file_path)
docs = loader.load()  # one Document per page

# 2) Chunk
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
splits = splitter.split_documents(docs)

# print(f"Pages: {len(docs)}")
# print(f"Chunks: {len(splits)}")

# max_len = max(len(doc.page_content) for doc in splits)
# print(f"Largest chunk: {max_len}")

# avg_len = sum(len(doc.page_content) for doc in splits) / len(splits)
# print(f"Average chunk: {avg_len:.0f}")

# 3) Embed + index
vector_store = Chroma.from_documents(
    documents=splits[:100],
    embedding=OllamaEmbeddings(model="embeddinggemma:latest"),
    persist_directory="./chroma_db",
    collection_name="islr_docs",
)
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})

# 4) Prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer ONLY from the provided context. If not found, say you don't know."),
    ("human", "Question: {question}\n\nContext:\n{context}")
])

# 5) Chain
llm = ChatOllama(model="gemma3:4b")

def format_docs(docs): 
    return "\n\n".join(d.page_content for d in docs)

parallel = RunnableParallel({
    "context": retriever | RunnableLambda(format_docs),
    "question": RunnablePassthrough()
})

chain = parallel | prompt | llm | StrOutputParser()

config = {
    "callbacks": [langfuse_handler]
}
# 6) Ask questions
print("PDF RAG ready. Ask a question (or Ctrl+C to exit).")
q = input("\nQ: ")
ans = chain.invoke(q.strip(), config=config)
print("\nA:", ans)