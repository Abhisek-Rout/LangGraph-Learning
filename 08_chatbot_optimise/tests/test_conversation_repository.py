import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.conversation_repository import ConversationRepository


class ConversationRepositoryTests(unittest.TestCase):
    def test_delete_conversation_removes_thread_from_checkpointer(self):
        deleted = []

        class FakeCheckpointer:
            def delete_thread(self, thread_id):
                deleted.append(thread_id)

        class FakeChatbot:
            checkpointer = FakeCheckpointer()

        repository = ConversationRepository(chatbot_instance=FakeChatbot())

        repository.delete_conversation('thread-123')

        self.assertEqual(deleted, ['thread-123'])


if __name__ == '__main__':
    unittest.main()
