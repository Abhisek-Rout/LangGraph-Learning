import streamlit as st
from langgraph_database_backend import chatbot, retrieve_all_threads
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from typing import TypedDict
import uuid

# ************************* Utility functions ****************************
class ChatTopic(TypedDict):
    topic: str

# ************************* Utility functions ****************************
def generate_thread_id():
    thread_id = uuid.uuid4()
    return thread_id

def reset_chat():
    # 3 things has to happen
    # a. Create a new thread_id and 
    # b. store in session state
    # c. Reset message history
    thread_id = generate_thread_id()
    chat_topic = 'New Conversation'

    st.session_state['thread_id'] = thread_id
    st.session_state['chat_topic'] = chat_topic

    add_thread(thread_id=thread_id)
    add_chat_topic(topic=chat_topic)

    st.session_state['message_history'] = []

def add_thread(thread_id):
    if thread_id not in st.session_state['chat_threads']:
        st.session_state['chat_threads'].append(thread_id)

def add_chat_topic(topic):
    if topic not in st.session_state['chat_topics']:
        st.session_state['chat_topics'].append(topic)

def update_chat_topic(old_topic, new_topic):
    for i, topic in enumerate(st.session_state['chat_topics']):
        if topic == old_topic:
            st.session_state['chat_topics'][i] = new_topic

def load_conversation(thread_id):
    CONFIG = {
        'configurable': {
            'thread_id': thread_id
        }
    }
    state = chatbot.get_state(config=CONFIG)
    return state.values.get('messages', [])

def convert_to_sys_compatible_msg(messages):
    converted_msg = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            role = 'user'
        else:
            role = 'ai'
        content = msg.content
        final_msg = {
            'role': role,
            'content': content
        }
        converted_msg.append(final_msg)
    return converted_msg

# ************************* Session Setup ****************************
# Add a special dictionary to store the state
if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = generate_thread_id()

if 'chat_topic' not in st.session_state:
    st.session_state['chat_topic'] = 'New Conversation'

if 'chat_threads' not in st.session_state:
    st.session_state['chat_threads'] = retrieve_all_threads()

if 'chat_topics' not in st.session_state:
    st.session_state['chat_topics'] = []

# Add thread_id to chat_threads at beginning of session
add_thread(st.session_state['thread_id'])
add_chat_topic(st.session_state['chat_topic'])

# ************************* Sidebar UI ****************************
st.sidebar.title('LangGraph Chatbot')

if st.sidebar.button('New Chat') and st.session_state['chat_topic'] != 'New Conversation':
    reset_chat()

st.sidebar.header('My Conversations')

for thread_id, chat_topic in zip(st.session_state['chat_threads'][::-1], st.session_state['chat_topics'][::-1]):
    if st.sidebar.button(str(chat_topic)):
        st.session_state['thread_id'] = thread_id
        messages = load_conversation(thread_id)
        sys_compatible_msgs = convert_to_sys_compatible_msg(messages)
        st.session_state['message_history'] = sys_compatible_msgs

# ************************* Main UI ****************************
# Loading of conversation history form session state
for msg in st.session_state['message_history']:
    with st.chat_message(msg.get('role')):
        st.text(msg.get('content'))

user_input = st.chat_input('Type here')

if user_input:
    if st.session_state['chat_topic'] == 'New Conversation':
        llm = ChatOllama(model="gemma3:4b")
        llm_with_structured_output = llm.with_structured_output(ChatTopic)
        new_chat_topic = llm_with_structured_output.invoke(f"Generate a short suitable title for the user's query: {user_input}")['topic']
        st.session_state['chat_topic'] = new_chat_topic
        update_chat_topic('New Conversation', new_chat_topic)
    user_msg = {
         'role': 'user',
         'content': user_input
    }
    st.session_state['message_history'].append(user_msg)
    with st.chat_message('user'):
        st.text(user_input)

    CONFIG = {
        'configurable': {
            'thread_id': st.session_state['thread_id']
        }
    }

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
