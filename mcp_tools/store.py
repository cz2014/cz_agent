"""
Workspace-local SQLite store for QE outputs.
"""
import os
import sqlite3
import json
from pathlib import Path
from typing import Dict, Optional, Any
from datetime import datetime
from contextlib import contextmanager


class QEOutputStore:
    """Workspace-local SQLite store for QE outputs."""

    def __init__(self, workspace: str = None):
        """Initialize store in workspace/.store/qe_outputs.db"""
        workspace = workspace or os.environ.get('AGENT_WORKSPACE', '.')
        store_dir = Path(workspace) / '.store'
        store_dir.mkdir(exist_ok=True)

        self.db_path = store_dir / 'qe_outputs.db'
        self._init_database()

    def _init_database(self):
        """Create tables if not exist."""
        with self._get_connection() as conn:
            conn.execute('''
                CREATE TABLE IF NOT EXISTS qe_outputs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_name TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    raw_xml TEXT NOT NULL,
                    -- Extracted values for fast queries
                    total_energy REAL,
                    converged BOOLEAN,
                    fermi_energy REAL,
                    pressure REAL,
                    -- JSON fields for complex data
                    forces_json TEXT,
                    stress_json TEXT,
                    atomic_symbols_json TEXT,
                    atomic_positions_json TEXT,
                    cell_parameters_json TEXT,
                    k_points_json TEXT,
                    eigenvalues_json TEXT,
                    parsed_json TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(task_name, timestamp)
                )
            ''')

            # Create indexes for common queries
            conn.execute('CREATE INDEX IF NOT EXISTS idx_task ON qe_outputs(task_name)')
            conn.execute('CREATE INDEX IF NOT EXISTS idx_converged ON qe_outputs(converged)')
            conn.execute('CREATE INDEX IF NOT EXISTS idx_energy ON qe_outputs(total_energy)')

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

    def store_output(self,
                     task_name: str,
                     file_path: str,
                     raw_xml: str,
                     parsed_data: Dict[str, Any]) -> int:
        """Store QE output with extracted fields for efficient queries."""

        # Extract scalar values
        total_energy = parsed_data.get('total_energy')
        converged = parsed_data.get('converged')
        fermi_energy = parsed_data.get('fermi_energy')
        pressure = parsed_data.get('pressure')

        # JSON encode complex structures
        forces_json = json.dumps(parsed_data.get('forces')) if parsed_data.get('forces') else None
        stress_json = json.dumps(parsed_data.get('stress')) if parsed_data.get('stress') else None
        atomic_symbols_json = json.dumps(parsed_data.get('atomic_symbols')) if parsed_data.get('atomic_symbols') else None
        atomic_positions_json = json.dumps(parsed_data.get('atomic_positions')) if parsed_data.get('atomic_positions') else None
        cell_parameters_json = json.dumps(parsed_data.get('cell_parameters')) if parsed_data.get('cell_parameters') else None
        k_points_json = json.dumps(parsed_data.get('k_points')) if parsed_data.get('k_points') else None
        eigenvalues_json = json.dumps(parsed_data.get('eigenvalues')) if parsed_data.get('eigenvalues') else None
        parsed_json = json.dumps(parsed_data)

        timestamp = datetime.now().isoformat()

        with self._get_connection() as conn:
            cursor = conn.execute('''
                INSERT OR REPLACE INTO qe_outputs
                (task_name, timestamp, file_path, raw_xml, total_energy,
                 converged, fermi_energy, pressure, forces_json, stress_json,
                 atomic_symbols_json, atomic_positions_json, cell_parameters_json,
                 k_points_json, eigenvalues_json, parsed_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (task_name, timestamp, file_path, raw_xml, total_energy,
                  converged, fermi_energy, pressure, forces_json, stress_json,
                  atomic_symbols_json, atomic_positions_json, cell_parameters_json,
                  k_points_json, eigenvalues_json, parsed_json))
            return cursor.lastrowid

    def get_latest(self, task_name: str) -> Optional[Dict]:
        """Get most recent output for a task."""
        with self._get_connection() as conn:
            row = conn.execute('''
                SELECT * FROM qe_outputs
                WHERE task_name = ?
                ORDER BY timestamp DESC
                LIMIT 1
            ''', (task_name,)).fetchone()

            if row:
                return self._row_to_dict(row)
        return None

    def get_raw_xml(self, task_name: str) -> Optional[str]:
        """Retrieve raw XML for a task."""
        with self._get_connection() as conn:
            row = conn.execute(
                'SELECT raw_xml FROM qe_outputs WHERE task_name = ? ORDER BY timestamp DESC LIMIT 1',
                (task_name,)
            ).fetchone()

            return row['raw_xml'] if row else None

    def fetch_field(self, calc_id: str, field: str) -> Any:
        """Fetch single field value from latest calculation.

        Args:
            calc_id: Task/calculation identifier
            field: Field name (e.g., 'eigenvalues', 'cell_parameters')

        Returns:
            Field value (scalar, list, or array)

        Raises:
            ValueError: If calc_id not found or field is None
        """
        row = self.get_latest(calc_id)
        if not row:
            raise ValueError(f"No data found for calc_id='{calc_id}'")

        value = row.get(field)
        if value is None:
            raise ValueError(
                f"Field '{field}' is None for calc_id='{calc_id}'. "
                f"This field may not be available for this calculation type."
            )

        return value

    def list_available_calculations(self) -> str:
        """List all available calculation records in the database.

        Returns:
            Formatted string listing available calc_ids for data_keys usage.
        """
        with self._get_connection() as conn:
            rows = conn.execute('''
                SELECT DISTINCT task_name
                FROM qe_outputs
                ORDER BY task_name
            ''').fetchall()

        if not rows:
            return (
                "Available calculation records in database: None\n\n"
                "The database is empty. If you need data, pass it directly in your code instead of using data_keys."
            )

        calc_ids = [row['task_name'] for row in rows]
        lines = ["Available calculation records in database (use these calc_ids for data_keys):"]
        lines.extend(f"- {calc_id}" for calc_id in calc_ids)
        lines.append(f"\nTotal: {len(calc_ids)} calculation record(s)\n")
        lines.append("If your needed data is NOT listed above, pass it directly in your code instead of using data_keys.")

        return "\n".join(lines)

    def _row_to_dict(self, row) -> Dict:
        """Convert SQLite row to dict, parsing JSON fields."""
        result = dict(row)
        # Parse JSON fields back to Python objects
        json_fields = ['forces_json', 'stress_json', 'atomic_symbols_json',
                       'atomic_positions_json', 'cell_parameters_json',
                       'k_points_json', 'eigenvalues_json', 'parsed_json']
        for field in json_fields:
            if field in result and result[field]:
                result[field.replace('_json', '')] = json.loads(result[field])
                del result[field]
        return result