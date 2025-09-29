from langchain_core.tools import tool
from services.mcp_client import MockMCPClient
import streamlit as st


@st.cache_resource
def get_mcp_client():
    return MockMCPClient()


@tool
def search_hotels_tool(destination: str, checkin_date: str, checkout_date: str, guests: int = 2) -> str:
    """Search for hotels in a destination.

    Args:
        destination: City or area to search
        checkin_date: Check-in date (YYYY-MM-DD)
        checkout_date: Check-out date (YYYY-MM-DD)
        guests: Number of guests
    """
    client = get_mcp_client()
    hotels = client.search_hotels(destination, checkin_date, checkout_date, guests)

    if not hotels:
        return f"No hotels found in {destination} for the specified dates"

    result = f"🏨 Found {len(hotels)} hotels in {destination}:\n\n"

    for i, hotel in enumerate(hotels, 1):
        amenities_str = ", ".join(hotel['amenities'][:4])
        if len(hotel['amenities']) > 4:
            amenities_str += f" (+{len(hotel['amenities']) - 4} more)"

        result += f"**{i}. {hotel['name']}**\n"
        result += f"• Price: ${hotel['price_per_night']}/night | Rating: {hotel['rating']}/5\n"
        result += f"• Location: {hotel['distance_to_center']} from center\n"
        result += f"• Amenities: {amenities_str}\n"
        result += f"• Hotel ID: `{hotel['id']}` (use this ID to book)\n\n"

    return result


@tool
def book_hotel_tool(hotel_id: str, checkin_date: str, checkout_date: str, guests: int = 2) -> str:
    """Book a specific hotel using its hotel ID.

    Args:
        hotel_id: The hotel ID from search results (e.g., HT001)
        checkin_date: Check-in date (YYYY-MM-DD)
        checkout_date: Check-out date (YYYY-MM-DD)
        guests: Number of guests
    """
    client = get_mcp_client()
    result = client.book_hotel(hotel_id, checkin_date, checkout_date, guests)

    if result["success"]:
        return f"""✅ **Hotel Booked Successfully!**

🏨 **Booking Details:**
• Booking ID: {result['booking_id']}
• Confirmation Code: {result['confirmation_code']}
• Check-in: {checkin_date}
• Check-out: {checkout_date}
• Guests: {guests}
• Status: {result['status']}

Your reservation is confirmed! Check-in details will be sent to your email."""
    else:
        return f"❌ Booking failed: {result.get('message', 'Unknown error occurred')}"
