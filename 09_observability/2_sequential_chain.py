from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama
from langfuse import get_client
from langfuse.langchain import CallbackHandler

load_dotenv()

# ************************** Observability *******************************
# Initialise langfuse clinet
langfuse = get_client()

# Initialiase langfuse CallbackHandler for langchain (tracing)
langfuse_handler = CallbackHandler()
# ***********************************************************************

prompt1 = PromptTemplate(
    template="Generate a detailed report on {topic}",
    input_variables=["topic"]
)

prompt2 = PromptTemplate(
    template="Generate a 5 pointer summary from the following text \n {text}",
    input_variables=["text"]
)

model = ChatOllama(model="gemma3:4b")

parser = StrOutputParser()

chain = prompt1 | model | parser | prompt2 | model | parser

config = {
     "callbacks": [langfuse_handler],
     "tags": ['report generation', 'summarization'],
      "metadata": {"model": "gemma3:4b", "parser": "StrOutputParser"}
}

result = chain.invoke(
    {"topic": "Reason behind frequent floods in Assam"},
    config=config
)

print(result)