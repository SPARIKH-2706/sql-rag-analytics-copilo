import re
from langchain_core.runnables import RunnableLambda

FORBIDDEN_KEYWORDS = {
    "DROP", "DELETE", "UPDATE", "INSERT", "ALTER",
    "TRUNCATE", "REPLACE", "CREATE", "ATTACH", "DETACH", "PRAGMA",
}


def validate_read_only_sql(sql_query: str) -> str:
    """Strips markdown fences and guarantees the query is a single read-only SELECT."""
    cleaned = sql_query.strip()
    cleaned = re.sub(r"^```(?:sql)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    statements = [s.strip() for s in cleaned.split(";") if s.strip()]
    if len(statements) != 1:
        raise ValueError("Blocked: Only a single SQL statement is allowed.")

    upper_sql = statements[0].upper()
    if not (upper_sql.startswith("SELECT") or upper_sql.startswith("WITH")):
        raise ValueError("Blocked: Only SELECT / CTE read-only queries are allowed.")

    tokens = set(re.findall(r"\b[A-Z]+\b", upper_sql))
    blocked = tokens.intersection(FORBIDDEN_KEYWORDS)
    if blocked:
        raise ValueError(f"Blocked forbidden SQL keyword(s): {', '.join(sorted(blocked))}")

    return statements[0]


sql_guardrail_runnable = RunnableLambda(validate_read_only_sql)