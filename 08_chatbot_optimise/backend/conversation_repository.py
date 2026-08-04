from datetime import datetime

from .chatbot import chatbot
from .database import get_connection


class ConversationRepository:

    def __init__(self, chatbot_instance=None, connection=None):
        self.chatbot = chatbot_instance or chatbot
        self.conn = connection or get_connection()
        self.initialize_database()

    def initialize_database(self):

        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS conversations (

                thread_id TEXT PRIMARY KEY,

                title TEXT NOT NULL,

                created_at TEXT NOT NULL,

                updated_at TEXT NOT NULL
            )
            """
        )

        self.conn.commit()

    def create_conversation(
        self,
        thread_id: str,
        title: str = "New Conversation"
    ):

        now = datetime.utcnow().isoformat()

        self.conn.execute(
            """
            INSERT INTO conversations
            VALUES (?, ?, ?, ?)
            """,
            (
                thread_id,
                title,
                now,
                now
            )
        )

        self.conn.commit()

    def update_title(
        self,
        thread_id: str,
        title: str
    ):

        now = datetime.utcnow().isoformat()

        self.conn.execute(
            """
            UPDATE conversations

            SET title = ?,
                updated_at = ?

            WHERE thread_id = ?
            """,
            (
                title,
                now,
                thread_id
            )
        )

        self.conn.commit()

    def touch_conversation(
        self,
        thread_id: str
    ):

        now = datetime.utcnow().isoformat()

        self.conn.execute(
            """
            UPDATE conversations

            SET updated_at = ?

            WHERE thread_id = ?
            """,
            (
                now,
                thread_id
            )
        )

        self.conn.commit()

    def get_all_conversations(self):

        rows = self.conn.execute(
            """
            SELECT *

            FROM conversations

            ORDER BY updated_at DESC
            """
        ).fetchall()

        return [dict(row) for row in rows]

    def get_conversation(self, thread_id):

        row = self.conn.execute(
            """
            SELECT *

            FROM conversations

            WHERE thread_id = ?
            """,
            (thread_id,)
        ).fetchone()

        if row is None:
            return None

        return dict(row)

    def delete_conversation(self, thread_id):

        try:
            checkpointer = getattr(self.chatbot, "checkpointer", None)
            if checkpointer is not None and hasattr(checkpointer, "delete_thread"):
                checkpointer.delete_thread(thread_id)
        except Exception:
            pass

        self.conn.execute(
            """
            DELETE FROM conversations

            WHERE thread_id = ?
            """,
            (thread_id,)
        )

        self.conn.commit()

