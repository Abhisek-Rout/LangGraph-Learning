import streamlit as st

from .message_utils import messages_to_dict


DEFAULT_SESSION_STATE = {
    "thread_id": None,
    "conversation_title": None,
    "message_history": [],
}


def initialize_session():
    """
    Initialize Streamlit session state.
    Called once at the beginning of app.py.
    """

    for key, value in DEFAULT_SESSION_STATE.items():
        if key not in st.session_state:
            st.session_state[key] = value


def clear_current_conversation():
    """
    Clears the currently opened conversation from the UI.

    This does NOT delete anything from the database.
    It only resets what is displayed in Streamlit.
    """

    st.session_state.thread_id = None
    st.session_state.conversation_title = None
    st.session_state.message_history = []


def set_current_conversation(
    thread_id: str,
    title: str,
    messages: list,
):
    """
    Loads an existing conversation into the UI.
    """

    st.session_state.thread_id = thread_id
    st.session_state.conversation_title = title
    st.session_state.message_history = messages_to_dict(messages)


def append_user_message(message: str):
    """
    Adds a user message to the UI history.
    """

    st.session_state.message_history.append(
        {
            "role": "user",
            "content": message,
        }
    )


def append_ai_message(message: str):
    """
    Adds an assistant message to the UI history.
    """

    st.session_state.message_history.append(
        {
            "role": "assistant",
            "content": message,
        }
    )


def current_thread_id():
    """
    Returns the active thread id.
    """

    return st.session_state.thread_id


def current_title():
    """
    Returns the active conversation title.
    """

    return st.session_state.conversation_title


def current_messages():
    """
    Returns the current UI message history.
    """

    return st.session_state.message_history


def has_active_conversation() -> bool:
    """
    True if a conversation is currently selected.
    """

    return st.session_state.thread_id is not None