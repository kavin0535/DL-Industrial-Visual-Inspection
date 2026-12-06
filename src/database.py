
import sqlite3
from pathlib import Path
from datetime import datetime


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Database location
DATABASE_DIR = PROJECT_ROOT / "outputs"
DATABASE_PATH = DATABASE_DIR / "inspection_history.db"


def get_connection():
    """
    Create and return a connection to the SQLite database.
    """

    # Make sure the outputs folder exists
    DATABASE_DIR.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DATABASE_PATH)

    # Return database rows as dictionary-like objects
    connection.row_factory = sqlite3.Row

    return connection


def initialize_database():
    """
    Create the inspections table if it does not already exist.
    """

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS inspections (
            inspection_id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            predicted_class TEXT NOT NULL,
            confidence REAL NOT NULL,
            status TEXT NOT NULL,
            defective_probability REAL NOT NULL,
            non_defective_probability REAL NOT NULL,
            inspection_time TEXT NOT NULL
        )
    """)

    connection.commit()
    connection.close()


def save_inspection(
    filename,
    predicted_class,
    confidence,
    status,
    defective_probability,
    non_defective_probability
):
    """
    Save one inspection result into the database.
    """

    connection = get_connection()

    cursor = connection.cursor()

    inspection_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    cursor.execute("""
        INSERT INTO inspections (
            filename,
            predicted_class,
            confidence,
            status,
            defective_probability,
            non_defective_probability,
            inspection_time
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        filename,
        predicted_class,
        confidence,
        status,
        defective_probability,
        non_defective_probability,
        inspection_time
    ))

    connection.commit()

    inspection_id = cursor.lastrowid

    connection.close()

    return inspection_id


def get_inspection_history():
    """
    Retrieve all inspection records, newest first.
    """

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute("""
        SELECT *
        FROM inspections
        ORDER BY inspection_id DESC
    """)

    records = cursor.fetchall()

    connection.close()

    return [dict(record) for record in records]


def get_inspection_summary():
    """
    Calculate basic inspection statistics.
    """

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute("""
        SELECT
            COUNT(*) AS total_inspections,
            SUM(
                CASE WHEN predicted_class = 'defective'
                THEN 1 ELSE 0 END
            ) AS defective_count,
            SUM(
                CASE WHEN predicted_class = 'non_defective'
                THEN 1 ELSE 0 END
            ) AS non_defective_count,
            SUM(
                CASE WHEN status = 'REVIEW'
                THEN 1 ELSE 0 END
            ) AS review_count
        FROM inspections
    """)

    result = cursor.fetchone()

    connection.close()

    return dict(result)
