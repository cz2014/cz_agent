"""
Workspace-local SQLite store for RAG evidence.
"""
import os
import sqlite3
import json
from pathlib import Path
from typing import Dict, Optional, Any, List
from datetime import datetime
from contextlib import contextmanager


class EvidenceStore:
    """Workspace-local SQLite store for RAG evidence.

    Shares workspace.db with QEOutputStore for consolidated storage.
    """

    def __init__(self, workspace: str = None):
        """Initialize store in workspace/.store/workspace.db"""
        workspace = workspace or os.environ.get('AGENT_WORKSPACE', '.')
        store_dir = Path(workspace) / '.store'
        store_dir.mkdir(exist_ok=True)

        # Share database with QEOutputStore
        self.db_path = store_dir / 'workspace.db'
        self._init_database()

    def _init_database(self):
        """Create tables if not exist."""
        with self._get_connection() as conn:
            # Main evidence table
            conn.execute('''
                CREATE TABLE IF NOT EXISTS rag_evidence (
                    key_id TEXT PRIMARY KEY,
                    query TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    source TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    score REAL NOT NULL,
                    summary TEXT,
                    raw_text TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')

            # Migration: Add run_id and summary_text columns if not exist
            # Check if columns exist
            cursor = conn.execute("PRAGMA table_info(rag_evidence)")
            columns = {row[1] for row in cursor.fetchall()}

            if 'run_id' not in columns:
                conn.execute('ALTER TABLE rag_evidence ADD COLUMN run_id TEXT')

            if 'summary_text' not in columns:
                conn.execute('ALTER TABLE rag_evidence ADD COLUMN summary_text TEXT')

            # Collective summary table
            conn.execute('''
                CREATE TABLE IF NOT EXISTS rag_collective_summary (
                    run_id TEXT PRIMARY KEY,
                    query TEXT NOT NULL,
                    summary_text TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')

            # Indexes for common queries
            conn.execute('CREATE INDEX IF NOT EXISTS idx_evidence_query ON rag_evidence(query)')
            conn.execute('CREATE INDEX IF NOT EXISTS idx_evidence_run ON rag_evidence(run_id)')

    @contextmanager
    def _get_connection(self):
        """Thread-safe connection context manager."""
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row  # Enable column access by name
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def store_evidence(self, evidence_record: Dict[str, Any]) -> str:
        """Store single evidence record.

        Args:
            evidence_record: Dict with keys: key_id, query, doc_id,
                           source, chunk_index, score, raw_text,
                           run_id (optional), summary_text (optional)

        Returns:
            key_id of stored record
        """
        with self._get_connection() as conn:
            # Extract optional fields
            run_id = evidence_record.get('run_id')
            summary_text = evidence_record.get('summary_text', '')

            conn.execute('''
                INSERT OR REPLACE INTO rag_evidence
                (key_id, query, doc_id, source, chunk_index,
                 score, summary, raw_text, run_id, summary_text)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                evidence_record['key_id'],
                evidence_record['query'],
                evidence_record['doc_id'],
                evidence_record['source'],
                evidence_record['chunk_index'],
                evidence_record['score'],
                '',  # Empty string for deprecated summary column (backward compatibility)
                evidence_record['raw_text'],
                run_id,
                summary_text
            ))

        return evidence_record['key_id']

    def query_evidence(self, query: str = None, limit: int = 10) -> List[Dict]:
        """Query evidence records with optional filters.

        Args:
            query: Filter by retrieval query text (partial match)
            limit: Maximum records to return

        Returns:
            List of evidence records as dicts
        """
        sql = 'SELECT * FROM rag_evidence WHERE 1=1'
        params = []

        if query:
            sql += ' AND query LIKE ?'
            params.append(f'%{query}%')

        sql += ' ORDER BY created_at DESC LIMIT ?'
        params.append(limit)

        with self._get_connection() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(row) for row in rows]

    def store_collective_summary(self, run_id: str, query: str, summary_text: str) -> None:
        """Store collective summary for a run.

        Args:
            run_id: Unique run identifier
            query: Original query text
            summary_text: Collective summary across all chunks
        """
        with self._get_connection() as conn:
            conn.execute('''
                INSERT OR REPLACE INTO rag_collective_summary
                (run_id, query, summary_text)
                VALUES (?, ?, ?)
            ''', (run_id, query, summary_text))

    def get_evidence_by_run(self, run_id: str) -> List[Dict]:
        """Fetch all evidence chunks for a specific run.

        Args:
            run_id: Unique run identifier

        Returns:
            List of evidence records with raw_text, summary_text, source, doc_id, chunk_index
        """
        with self._get_connection() as conn:
            rows = conn.execute('''
                SELECT raw_text, summary_text, source, doc_id, chunk_index, score
                FROM rag_evidence
                WHERE run_id = ?
                ORDER BY created_at DESC
            ''', (run_id,)).fetchall()
            return [dict(row) for row in rows]

    def get_collective_summary(self, run_id: str) -> Optional[Dict]:
        """Fetch collective summary with complete metadata for a specific run.

        Args:
            run_id: Unique run identifier

        Returns:
            Dict with query_id, query, summary keys, or None if not found
        """
        with self._get_connection() as conn:
            row = conn.execute('''
                SELECT run_id, query, summary_text
                FROM rag_collective_summary
                WHERE run_id = ?
            ''', (run_id,)).fetchone()
            if row:
                return {
                    'query_id': row['run_id'],
                    'query': row['query'],
                    'summary': row['summary_text']
                }
            return None

    def list_all_collective_summaries(self) -> List[Dict]:
        """Fetch all collective summaries from database with XML-friendly keys.

        Returns:
            List of dicts with query_id, query, summary keys (suitable for XML conversion)
        """
        with self._get_connection() as conn:
            rows = conn.execute('''
                SELECT run_id, query, summary_text
                FROM rag_collective_summary
                ORDER BY created_at DESC
            ''').fetchall()
            return [{
                'query_id': row['run_id'],
                'query': row['query'],
                'summary': row['summary_text']
            } for row in rows]

    def get_evidence_by_keys(self, key_ids: List[str]) -> List[Dict]:
        """Fetch evidence records by key_id list.

        Args:
            key_ids: List of evidence key_ids to fetch

        Returns:
            List of dicts with key_id, summary_text, raw_text, source, score, doc_id, chunk_index, run_id
        """
        if not key_ids:
            return []

        with self._get_connection() as conn:
            # Build placeholders for SQL IN clause
            placeholders = ','.join('?' * len(key_ids))
            query = f'''
                SELECT key_id, summary_text, raw_text, source, score, doc_id, chunk_index, run_id, query
                FROM rag_evidence
                WHERE key_id IN ({placeholders})
            '''
            rows = conn.execute(query, key_ids).fetchall()
            return [dict(row) for row in rows]