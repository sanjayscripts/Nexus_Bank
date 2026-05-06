import sqlite3

conn = sqlite3.connect("database.db")
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT,
    account_no TEXT UNIQUE,
    email TEXT,
    balance REAL
)
""")

conn.commit()
conn.close()

print("Database initialized successfully")
