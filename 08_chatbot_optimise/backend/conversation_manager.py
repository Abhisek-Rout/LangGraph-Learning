from .observability import get_langfuse_handler
from .chatbot import chatbot as default_chatbot

from .conversation_repository import ConversationRepository
from .conversation_service import ConversationService

from langchain_core.messages import HumanMessage

import uuid

class ConversationManager:

    DEFAULT_TITLE = "New Conversation"

    def __init__(self, chatbot=None, repository=None, service=None):
        self.chatbot = chatbot or default_chatbot
        self.repository = repository or ConversationRepository(chatbot_instance=self.chatbot)
        self.service = service or ConversationService(chatbot_instance=self.chatbot)

    def create_chat(self):

        thread_id = str(uuid.uuid4())

        self.repository.create_conversation(
            thread_id,
            self.DEFAULT_TITLE,
        )

        return {
            "thread_id": thread_id,
            "title": self.DEFAULT_TITLE,
            "messages": [],
        }

    def conversations(self):

        return self.repository.get_all_conversations()

    def open_chat(self, thread_id):

        conversation = self.repository.get_conversation(thread_id)

        messages = self.service.load_conversation(
            thread_id
        )

        return {
            "thread_id": thread_id,
            "title": conversation["title"],
            "messages": messages,
        }

    def delete_chat(self, thread_id):

        self.repository.delete_conversation(
            thread_id
        )

        return True

    def rename_chat(
        self,
        thread_id,
        title,
    ):

        self.repository.update_title(
            thread_id,
            title,
        )

    def send_message(
        self,
        thread_id,
        user_input,
    ):
        conversation = self.repository.get_conversation(thread_id)

        title = self.DEFAULT_TITLE
        if conversation is not None:
            title = conversation["title"]

        if title == self.DEFAULT_TITLE:
            title = self.service.generate_conversation_title(user_input)
            self.repository.update_title(thread_id, title)

        # Attach langfuse callback handler lazily; if Langfuse isn't available,
        # omit callbacks so the app still runs without the optional dependency.
        handler = get_langfuse_handler()

        config = {
            "configurable": {
                "thread_id": thread_id
            },
            "metadata": {
                "thread_id": thread_id
            },
            "run_name": "chat_turn",
        }

        if handler is not None:
            config["callbacks"] = [handler]

        stream = self.chatbot.stream(
            {
                "messages": [
                    HumanMessage(user_input)
                ]
            },
            config=config,
            stream_mode="messages",
        )

        return {
            "stream": stream,
            "title": title,
        }

    def finish_chat(
        self,
        thread_id,
    ):

        self.repository.touch_conversation(
            thread_id
        )