from langchain_core.messages import HumanMessage

from .observability import observe

from .chatbot import chatbot

try:
    from langchain_ollama import ChatOllama
except ImportError:  # pragma: no cover
    ChatOllama = None


class ConversationService:

    def __init__(self, chatbot_instance=None, llm=None):
        self.chatbot = chatbot_instance or chatbot
        self.llm = llm or (ChatOllama(model="gemma3:4b") if ChatOllama is not None else None)

    @observe(name="generate_conversation_title", as_type="generation")
    def generate_conversation_title(self, user_input: str) -> str:
        cleaned = " ".join(user_input.strip().split())

        if not cleaned:
            return "New Conversation"

        if self.llm is None:
            return cleaned[:60].rstrip()

        try:
            response = self.llm.invoke([
                HumanMessage(
                    content=(
                        "Generate a very short conversation title (max 4 words) "
                        "based on the user's request. Return only the title."
                        f"\nUser request: {cleaned}"
                    )
                )
            ])
            title = getattr(response, "content", "")
            title = " ".join(str(title).split())
            if title:
                return title[:60].rstrip()
        except Exception:
            pass

        return cleaned[:60].rstrip()

    def load_conversation(self, thread_id: str):

        config = {
            "configurable": {
                "thread_id": thread_id
            }
        }

        state = self.chatbot.get_state(config)

        return state.values.get("messages", [])

