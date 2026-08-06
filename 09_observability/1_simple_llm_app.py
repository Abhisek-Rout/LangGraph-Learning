from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langfuse import get_client
from langfuse.langchain import CallbackHandler


load_dotenv()

# ************************** Observability *******************************
# Initialise langfuse clinet
langfuse = get_client()

# Initialiase langfuse CallbackHandler for langchain (tracing)
langfuse_handler = CallbackHandler()
# ***********************************************************************

prompt = PromptTemplate.from_template("{question}")

model = ChatOllama(model="gemma3:4b")

parser = StrOutputParser()

# chain: prompt -> model -> parser
chain = prompt | model | parser

result = chain.invoke(
    {"question": "What is the capital of Oman?"},
    config={
        "callbacks": [langfuse_handler]
    }
)

print(result)