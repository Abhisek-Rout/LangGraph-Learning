import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.conversation_service import ConversationService


class ConversationServiceTitleTests(unittest.TestCase):
    def test_generate_conversation_title_uses_llm_response(self):
        class FakeLLM:
            def invoke(self, messages):
                return SimpleNamespace(content='Travel planning')

        service = ConversationService(llm=FakeLLM())
        title = service.generate_conversation_title('Help me plan a trip to Europe')

        self.assertEqual(title, 'Travel planning')

    def test_generate_conversation_title_falls_back_when_llm_fails(self):
        class FakeLLM:
            def invoke(self, messages):
                raise RuntimeError('model unavailable')

        service = ConversationService(llm=FakeLLM())
        title = service.generate_conversation_title('Explain quantum computing simply')

        self.assertEqual(title, 'Explain quantum computing simply')


if __name__ == '__main__':
    unittest.main()
