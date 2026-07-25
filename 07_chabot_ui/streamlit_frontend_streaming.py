import streamlit as st
from langgraph_backend import chatbot
from langchain_core.messages import HumanMessage

CONFIG = {
        'configurable': {
            'thread_id': 'thread-1'
        }
    }

# Add a special dictionary to store the state
if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

for msg in st.session_state['message_history']:
    with st.chat_message(msg.get('role')):
        st.text(msg.get('content'))

user_input = st.chat_input('Type here')

if user_input:
    user_msg = {
         'role': 'user',
         'content': user_input
    }
    st.session_state['message_history'].append(user_msg)
    with st.chat_message('user'):
        st.text(user_input)


    # Implement streaming in LLM invocation
    with st.chat_message('ai'):
        stream = chatbot.stream(
            {'messages': [HumanMessage(user_input)]},
            config=CONFIG,
            stream_mode="messages"
        )

        # Chunks are rendered in real time
        ai_message = st.write_stream(
            chunk.content for chunk, metadata in stream
        )
    # complete ai message is gathered
    ai_msg = {
        'role': 'ai',
        'content': ai_message
    }
    # stored in the history
    st.session_state['message_history'].append(ai_msg)
