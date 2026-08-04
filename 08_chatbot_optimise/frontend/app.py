import os
import sys

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import streamlit as st

from backend.conversation_manager import ConversationManager

from frontend.session_manager import (
    initialize_session,
    set_current_conversation,
    current_messages,
    current_thread_id,
    append_user_message,
    append_ai_message,
)

from frontend.message_utils import (
    display_role,
)


def render_conversations(manager):
    conversations = manager.conversations()

    for conversation in conversations:
        selected = (
            conversation["thread_id"]
            == current_thread_id()
        )

        button_type = (
            "primary"
            if selected
            else "secondary"
        )

        col_title, col_delete = st.columns([4, 1])

        with col_title:
            if st.button(
                conversation["title"],
                use_container_width=True,
                type=button_type,
                key=f"conv_{conversation['thread_id']}",
            ):
                chat = manager.open_chat(
                    conversation["thread_id"]
                )

                set_current_conversation(
                    thread_id=chat["thread_id"],
                    title=chat["title"],
                    messages=chat["messages"],
                )

                st.rerun()

        with col_delete:
            if st.button(
                "🗑️",
                key=f"del_{conversation['thread_id']}",
                use_container_width=True,
            ):
                manager.delete_chat(conversation["thread_id"])

                if current_thread_id() == conversation["thread_id"]:
                    st.session_state.thread_id = None
                    st.session_state.conversation_title = None
                    st.session_state.message_history = []

                st.rerun()

# -------------------------------------------------------
# Page Configuration
# -------------------------------------------------------

st.set_page_config(
    page_title="LangGraph Chatbot",
    page_icon="💬",
    layout="wide",
)

initialize_session()

if "manager" not in st.session_state:
    st.session_state.manager = ConversationManager()

manager = st.session_state.manager

st.title("💬 LangGraph Chatbot")

# -------------------------------------------------------
# Sidebar
# -------------------------------------------------------

with st.sidebar:

    st.title("Conversations")

    if st.button(
        "➕ New Chat",
        use_container_width=True,
    ):

        conversation = manager.create_chat()

        set_current_conversation(
            thread_id=conversation["thread_id"],
            title=conversation["title"],
            messages=conversation["messages"],
        )

        st.rerun()

    st.divider()

    render_conversations(manager)

# -------------------------------------------------------
# Ensure at least one conversation exists
# -------------------------------------------------------

if current_thread_id() is None:

    conversations = manager.conversations()

    if conversations:

        first = conversations[0]

        chat = manager.open_chat(
            first["thread_id"]
        )

        set_current_conversation(
            thread_id=chat["thread_id"],
            title=chat["title"],
            messages=chat["messages"],
        )

    else:

        chat = manager.create_chat()

        set_current_conversation(
            thread_id=chat["thread_id"],
            title=chat["title"],
            messages=chat["messages"],
        )

# -------------------------------------------------------
# Display Current Conversation
# -------------------------------------------------------

st.subheader(
    st.session_state.conversation_title
)

for message in current_messages():

    with st.chat_message(
        display_role(message["role"])
    ):

        st.markdown(
            message["content"]
        )

# -------------------------------------------------------
# Chat Input
# -------------------------------------------------------

user_input = st.chat_input(
    "Type your message..."
)

if user_input:

    # -------------------------------------------------------
    # Display User Message
    # -------------------------------------------------------

    with st.chat_message("user"):
        st.markdown(user_input)

    append_user_message(user_input)

    # -------------------------------------------------------
    # Stream Assistant Response
    # -------------------------------------------------------

    response = manager.send_message(
        current_thread_id(),
        user_input,
    )

    stream = response["stream"]

    st.session_state.conversation_title = response["title"]

    with st.chat_message("assistant"):

        ai_response = st.write_stream(
            chunk.content
            for chunk, metadata in stream
            if chunk.content
        )

    manager.finish_chat(
        current_thread_id()
    )

    # -------------------------------------------------------
    # Store assistant response
    # -------------------------------------------------------

    append_ai_message(ai_response)

    # -------------------------------------------------------
    # Refresh sidebar ordering
    # -------------------------------------------------------

    st.rerun()