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


    # chatbot invocation
    response = chatbot.invoke({
            'messages': [HumanMessage(user_input)]
        },
        config=CONFIG)

    ai_message = response['messages'][-1].content
    ai_msg = {
         'role': 'ai',
         'content': ai_message
    }
    st.session_state['message_history'].append(ai_msg)
    with st.chat_message('ai'):
        st.text(ai_message)

