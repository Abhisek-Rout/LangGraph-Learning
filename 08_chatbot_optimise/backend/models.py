from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


class Conversation(TypedDict):
    thread_id: str
    title: str
    created_at: str
    updated_at: str