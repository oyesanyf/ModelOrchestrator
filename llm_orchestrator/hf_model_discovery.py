import sqlite3
from huggingface_hub import HfApi

class HuggingFaceModelDatabase:
    def __init__(self, db_path="hf_models.db"):
        self.db_path = db_path
        self.conn = sqlite3.connect(self.db_path)
        self.create_table()

    def create_table(self):
        cursor = self.conn.cursor()
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS models (
            id INTEGER PRIMARY KEY,
            model_id TEXT UNIQUE,
            author TEXT,
            last_modified TEXT,
            likes INTEGER,
            private BOOLEAN,
            sha TEXT,
            downloads INTEGER,
            tags TEXT
        )
        """)
        self.conn.commit()

    def add_model(self, model_info):
        cursor = self.conn.cursor()
        cursor.execute("""
        INSERT OR REPLACE INTO models (model_id, author, last_modified, likes, private, sha, downloads, tags)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            model_info.modelId,
            model_info.author,
            model_info.lastModified,
            model_info.likes,
            model_info.private,
            model_info.sha,
            model_info.downloads,
            ",".join(model_info.tags)
        ))
        self.conn.commit()

class EnhancedHuggingFaceDiscovery:
    def __init__(self, db_path="hf_models.db"):
        self.api = HfApi()
        self.db = HuggingFaceModelDatabase(db_path)

    def discover_and_store_models(self):
        models = self.api.list_models(full=True)
        for model in models:
            self.db.add_model(model)

if __name__ == "__main__":
    discovery = EnhancedHuggingFaceDiscovery()
    discovery.discover_and_store_models()

class SmartModelSelector:
    def __init__(self, db_path="hf_models.db"):
        self.db_path = db_path
        self.conn = sqlite3.connect(self.db_path)

    def select_best_model(self, task_category: str):
        cursor = self.conn.cursor()
        # This is a simplified selection logic. A real implementation would be more complex.
        cursor.execute("SELECT model_id FROM models WHERE tags LIKE ? ORDER BY downloads DESC, likes DESC LIMIT 1", (f"%{task_category}%",))
        result = cursor.fetchone()
        return result[0] if result else None
