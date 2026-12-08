import os
import sqlite3
import pandas as pd
from langchain_community.utilities import SQLDatabase


def load_uploaded_files_to_sqlite(uploaded_files, session_db_path: str) -> list[str]:
    """
    Converts one or more user-uploaded CSV/Excel files into tables
    inside a session-isolated SQLite database.
    Returns the list of created table names.
    """
    os.makedirs(os.path.dirname(session_db_path), exist_ok=True)
    conn = sqlite3.connect(session_db_path)
    created_tables = []

    try:
        for uploaded_file in uploaded_files:
            file_name = uploaded_file.name.lower()
            base_name = os.path.splitext(os.path.basename(file_name))[0]
            table_name = (
                "".join(c if c.isalnum() else "_" for c in base_name).strip("_")
                or "uploaded_table"
            )

            if file_name.endswith(".csv"):
                df = pd.read_csv(uploaded_file)
                df.columns = _clean_columns(df.columns)
                df.to_sql(table_name, conn, if_exists="replace", index=False)
                created_tables.append(table_name)

            elif file_name.endswith((".xlsx", ".xls")):
                excel_sheets = pd.read_excel(uploaded_file, sheet_name=None)
                for sheet_name, df in excel_sheets.items():
                    clean_sheet = "".join(
                        c if c.isalnum() else "_" for c in sheet_name.lower()
                    ).strip("_")
                    full_table = (
                        f"{table_name}_{clean_sheet}"
                        if len(excel_sheets) > 1
                        else table_name
                    )
                    df.columns = _clean_columns(df.columns)
                    df.to_sql(full_table, conn, if_exists="replace", index=False)
                    created_tables.append(full_table)

            else:
                raise ValueError(
                    f"Unsupported file format: {uploaded_file.name}. Upload .csv or .xlsx files."
                )
    finally:
        conn.close()

    return created_tables


def _clean_columns(columns) -> list[str]:
    """Normalizes column names so SQLite queries never fail on spaces or symbols."""
    return [
        "".join(c if c.isalnum() else "_" for c in str(col)).strip("_").lower()
        for col in columns
    ]


def get_sql_database(db_path: str) -> SQLDatabase:
    """Returns a LangChain SQLDatabase wrapper for live schema inspection and querying."""
    return SQLDatabase.from_uri(f"sqlite:///{db_path}", sample_rows_in_table_info=3)