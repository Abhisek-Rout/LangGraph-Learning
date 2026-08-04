import os
import sqlite3

BASE_DIR = os.path.dirname(__file__)
DATABASE = os.path.join(BASE_DIR, "chatbot_optimiz.db")


def get_connection():

    conn = sqlite3.connect(
        DATABASE,
        check_same_thread=False
    )

    conn.row_factory = sqlite3.Row

    return conn