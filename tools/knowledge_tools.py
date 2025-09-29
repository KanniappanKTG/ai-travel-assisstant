from langchain_core.tools import tool
from services.mcp_client import MockMCPClient
import streamlit as st


@st.cache_resource
def get_mcp_client():
    return MockMCPClient()


@tool
def search_knowledge_base_tool(query: str) -> str:
    """Search the company knowledge base for policies, procedures, and information.

    Args:
        query: The search query about policies, services, or procedures
    """
    client = get_mcp_client()
    results = client.search_knowledge_base(query)

    if not results:
        return """I couldn't find specific information about your query in our knowledge base. 

For detailed assistance, please:
• Contact our 24/7 support team
• Check our website's FAQ section  
• Ask me a more specific question

Is there anything else I can help you with?"""

    response = "📚 **Based on our policies and documentation:**\n\n"

    for i, doc in enumerate(results, 1):
        response += f"**{i}.** {doc['content']}\n\n"

    response += "*Need more specific information? Feel free to ask!*"

    return response