from langchain_core.tools import tool
from services.mcp_client import MockMCPClient
import streamlit as st


@st.cache_resource
def get_mcp_client():
    return MockMCPClient()


@tool
def search_flights_tool(origin: str, destination: str, departure_date: str, passengers: int = 1) -> str:
    """Search for flights between two cities.

    Args:
        origin: Departure city or airport code
        destination: Arrival city or airport code
        departure_date: Date in YYYY-MM-DD format
        passengers: Number of passengers
    """
    print(f"Searching flights from {origin} to {destination} on {departure_date} for {passengers} passengers")
    client = get_mcp_client()
    flights = client.search_flights(origin, destination, departure_date, passengers)

    if not flights:
        return f"No flights found from {origin} to {destination} on {departure_date}"

    result = f"✈️ Found {len(flights)} flights from {origin} to {destination}:\n\n"

    for i, flight in enumerate(flights, 1):
        result += f"**{i}. {flight['airline']} {flight['flight_number']}**\n"
        result += f"• Departure: {flight['departure']} | Arrival: {flight['arrival']}\n"
        result += f"• Duration: {flight['duration']} | Stops: {flight['stops']}\n"
        result += f"• Price: ${flight['price']} | Rating: {flight['rating']}/5\n"
        result += f"• Flight ID: `{flight['id']}` (use this ID to book)\n\n"

    return result


@tool
def book_flight_tool(flight_id: str, passengers: int = 1) -> str:
    """Book a specific flight using its flight ID.

    Args:
        flight_id: The flight ID from search results (e.g., FL001)
        passengers: Number of passengers to book for
    """
    client = get_mcp_client()
    result = client.book_flight(flight_id, passengers)

    if result["success"]:
        return f"""✅ **Flight Booked Successfully!**

                🎫 **Booking Details:**
                • Booking ID: {result['booking_id']}
                • Confirmation Code: {result['confirmation_code']}
                • Status: {result['status']}
                • Passengers: {passengers}
                
                Your flight is confirmed! You'll receive a confirmation email shortly.
                """
    else:
        return f"❌ Booking failed: {result.get('message', 'Unknown error occurred')}"
