from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    BaseMessage,
)


def message_to_dict(message: BaseMessage | dict) -> dict:
    """
    Convert a LangChain message or a pre-built dictionary into a
    Streamlit-compatible dictionary.
    """

    if isinstance(message, dict):
        return {
            "role": message.get("role", "assistant"),
            "content": message.get("content", ""),
        }

    if isinstance(message, HumanMessage):
        role = "user"

    elif isinstance(message, AIMessage):
        role = "assistant"

    elif isinstance(message, SystemMessage):
        role = "system"

    elif isinstance(message, ToolMessage):
        role = "tool"

    else:
        role = "assistant"

    return {
        "role": role,
        "content": message.content,
    }


def messages_to_dict(messages: list[BaseMessage | dict]) -> list[dict]:
    """
    Convert a list of LangChain messages or dictionaries into
    Streamlit compatible dictionaries.
    """

    return [
        message_to_dict(message)
        for message in messages
    ]


def display_role(role: str) -> str:
    """
    Convert internal role names into the
    values expected by st.chat_message().
    """

    mapping = {
        "user": "user",
        "assistant": "assistant",
        "system": "assistant",
        "tool": "assistant",
    }

    return mapping.get(role, "assistant")


def latest_user_message(messages: list[dict]) -> str | None:
    """
    Returns the most recent user message.
    Useful for title generation or analytics.
    """

    for message in reversed(messages):

        if message["role"] == "user":
            return message["content"]

    return None


def latest_ai_message(messages: list[dict]) -> str | None:
    """
    Returns the most recent assistant response.
    """

    for message in reversed(messages):

        if message["role"] == "assistant":
            return message["content"]

    return None