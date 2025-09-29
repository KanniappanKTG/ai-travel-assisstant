from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate
from config.settings import LLM_CONFIG, SYSTEM_PROMPTS
from tools import (
    search_flights_tool, book_flight_tool, search_hotels_tool,
    book_hotel_tool, get_bookings_tool, cancel_booking_tool,
    search_knowledge_base_tool
)
import os
import json

class TravelToolAgent:
    """Agent with limited tool calling capabilities"""

    def __init__(self):
        self.llm = ChatGoogleGenerativeAI(
            model=LLM_CONFIG["model"],
            google_api_key=os.environ["GOOGLE_API_KEY"],
            temperature=LLM_CONFIG["temperature"],
            max_tokens=LLM_CONFIG["max_tokens"]
        )

        self.tools = [
            search_flights_tool,
            book_flight_tool,
            search_hotels_tool,
            book_hotel_tool,
            get_bookings_tool,
            cancel_booking_tool,
            search_knowledge_base_tool
        ]

        self.agent = self._create_agent()
        self.executor = AgentExecutor(
            agent=self.agent,
            tools=self.tools,
            verbose=False,
            max_iterations=3,  # Limited iterations
            handle_parsing_errors=True
        )

    def _create_agent(self):
        """Create the tool calling agent"""
        prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPTS["main_agent"]),
            ("human", "{input}"),
            ("placeholder", "{agent_scratchpad}"),
        ])

        return create_tool_calling_agent(self.llm, self.tools, prompt)

    def execute(self, user_input: str, context: dict = None) -> str:
        """Execute the agent with user input and preferences

        Args:
            user_input: The user's request
            preferences: JSON string of extracted preferences (optional)

        Returns:
            Agent's response
        """
        try:
            # Build the context string
            conversation_context = ""
            # Add conversation history
            if context and context.get("conversation_history"):
                recent_messages = context["conversation_history"][-6:]
                conversation_context = "\n\nRecent conversation:\n"
                for msg in recent_messages:
                    role = "Human" if msg["role"] == "user" else "Assistant"
                    conversation_context += f"{role}: {msg['content']}\n"
            # Add extracted preferences
            preferences_context = ""
            if context and context.get("extracted_preferences"):
                preferences_context = "\n\nUser Preferences:\n"
                preferences_context += json.dumps(context.get("extracted_preferences"), indent=2)
                preferences_context += "\n\nUse these preferences as required to call the respective tool's input when calling tools."
                preferences_context += "\n\nPriority should be given to User Preference, followed by Current request and then conversation history. "
                preferences_context += "\n\nUse these preferences as required to call the respective tool's input when calling tools."

            # Combine all context with current input
            full_input = f"{conversation_context}{preferences_context}\n\nCurrent request: {user_input}"

            result = self.executor.invoke({
                "input": full_input,
                "context": context or {}
            })
            return result.get("output", "I apologize, but I couldn't process your request.")

        except Exception as e:
            return f"I encountered an error while processing your request. Please try rephrasing or contact support. Error: {str(e)}"


# Example usage showing how to call the agent with preferences
def example_usage():
    """Example of how to use the agent with extracted preferences"""

    # Initialize the agent
    agent = TravelToolAgent()

    # User input
    user_input = "Search flight for my paris trip next month for a week"

    # Extracted preferences (from your preference extraction system)
    extracted_preferences = {
        'destination': 'Paris',
        'departure_airport': 'London',
        'arrival_airport': 'Paris',
        'departure_date': '2025-10-01',
        'return_dates': '2025-10-08',
        'flight_class': 'economy',
        'adults': 1,
        'children': 0
    }

    # Build context with preferences
    context = {
        "extracted_preferences": extracted_preferences,
        "conversation_history": []  # Add any conversation history here
    }

    # Execute the agent
    response = agent.execute(user_input, context)
    print(response)

if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    example_usage()