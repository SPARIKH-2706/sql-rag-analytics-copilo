from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class RouteDecision(BaseModel):
    """Routes the user's question to SQL, Document RAG, or both."""
    route: Literal["sql", "rag", "hybrid"] = Field(
        description="Use 'sql' for numeric/table queries, 'rag' for PDF/text questions, or 'hybrid' when both are needed."
    )


class SQLPlan(BaseModel):
    """Structured output for the SQL generation step."""
    sql_query: str = Field(
        description="A valid, read-only SQLite SELECT query to answer the user's question."
    )
    reasoning: str = Field(
        description="Brief explanation of why these tables and columns were chosen."
    )
    chart_type: Literal["bar", "line", "pie", "none"] = Field(
        description="Best chart type to visualize the query result, or 'none' if it's a single number."
    )
    x_label: Optional[str] = Field(
        default=None, description="Label for the X-axis or category."
    )
    y_label: Optional[str] = Field(
        default=None, description="Label for the Y-axis or numeric metric."
    )


class AnalyticsResponse(BaseModel):
    """Structured output for the final insight + chart payload."""
    summary: str = Field(
        description="Clear, concise plain-English business insight answering the user's question."
    )
    chart_title: Optional[str] = Field(
        default=None, description="Short title for the chart."
    )
    labels: List[str] = Field(
        default_factory=list, description="Category or time labels for the chart."
    )
    values: List[float] = Field(
        default_factory=list, description="Numeric values corresponding to each label."
    )