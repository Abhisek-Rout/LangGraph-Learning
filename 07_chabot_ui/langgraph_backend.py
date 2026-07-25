from langgraph.graph import START, END, StateGraph
from langchain_ollama import ChatOllama
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, HumanMessage
from typing import TypedDict, Annotated
from langgraph.checkpoint.memory import MemorySaver

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

# Create llm
llm = ChatOllama(model="gemma3:4b")

def chat_node(state: ChatState):
    # print("STATE:", state)

    messages = state["messages"]
    # print("MESSAGES:", messages)

    response = llm.invoke(messages)

    return {"messages": [response]}

# Create graph
# Create a checkpointer to store the recent conversations
checkpointer = MemorySaver()
graph = StateGraph(ChatState)

# nodes
graph.add_node('chat_node', chat_node)

# edges
graph.add_edge(START, 'chat_node')
graph.add_edge('chat_node', END)

# While compiling add that checkpointing configuration
chatbot = graph.compile(checkpointer=checkpointer)

