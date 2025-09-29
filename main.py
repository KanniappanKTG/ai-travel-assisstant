from pprint import pprint

import streamlit as st
from agents.decision_agent import TravelDecisionGraph
from config.settings import APP_CONFIG
from models.state import TravelState
import uuid
from dotenv import load_dotenv
load_dotenv()


def initialize_session_state():
    """Initialize Streamlit session state"""
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    if 'decision_graph' not in st.session_state:
        st.session_state.decision_graph = None
    if 'thread_id' not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())
    if 'travel_state' not in st.session_state:
        st.session_state.travel_state = TravelState(
                    user_input="",
                    conversation_history=[],  # Include full history
                    user_intent="",
                    trip_details={},
                    search_results=[],
                    booking_status={},
                    tools_used=[],
                    decision_made=False,
                    needs_clarification=False,
                    final_response="",
                    confidence_score=0.0,
                    next_action=""
                )


def main():
    st.set_page_config(**APP_CONFIG)
    initialize_session_state()

    st.title("✈️ AI Travel Assistant")
    st.markdown("*Powered by Gemini Flash 2.0, LangChain & LangGraph Decision Engine*")

    # Initialize decision graph
    if not st.session_state.decision_graph:
        st.session_state.decision_graph = TravelDecisionGraph()

    # Chat Interface
    display_chat_interface()


def display_chat_interface():
    """Display the main chat interface"""
    st.markdown("---")

    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    if prompt := st.chat_input(""):
        handle_user_input(prompt)

    # Quick action buttons
    # display_quick_actions()

def handle_user_input(prompt: str):
    """Handle user input and get AI response"""
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    # pprint(st.session_state.messages)
    with st.chat_message("user"):
        st.markdown(prompt)

    # Get AI response
    with st.chat_message("assistant"):
        with st.spinner("🤖 AI Decision Engine is processing..."):
            try:
                # Create initial state with conversation history
                travel_state = st.session_state.travel_state
                travel_state["user_input"] = prompt
                travel_state["conversation_history"] = st.session_state.messages.copy()
                # pprint(travel_state)
                # Run through decision graph with thread_id for memory
                config = {"configurable": {"thread_id": st.session_state.thread_id}}
                result = st.session_state.decision_graph.graph.invoke(
                    travel_state,
                    config
                )
                # pprint(result)
                # Display response
                if result.get("final_response"):
                    st.markdown(result["final_response"])
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": result["final_response"]
                    })
                else:
                    st.error("No response generated. Please try again.")
                st.session_state.travel_state = result

            except Exception as e:
                st.error(f"Error: {str(e)}")

    # # Quick action buttons
    # display_quick_actions()


# def display_quick_actions():
#     """Display quick action buttons"""
#     print(len(st.session_state.messages))
#     if len(st.session_state.messages) == 0:
#         st.markdown("---")
#         st.markdown("**💡 Quick Actions:**")
#
#         col1, col2, col3, col4 = st.columns(4)
#
#         with col1:
#             if st.button("🗺️ Plan Trip"):
#                 handle_user_input("I want to plan a new trip")
#
#         with col2:
#             if st.button("✈️ Find Flights"):
#                 handle_user_input("Help me search for flights")
#
#         with col3:
#             if st.button("🏨 Book Hotel"):
#                 handle_user_input("I need to find a hotel")
#
#         with col4:
#             if st.button("📋 My Bookings"):
#                 handle_user_input("Show me my current bookings")


if __name__ == "__main__":
    main()