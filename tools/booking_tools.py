from langchain_core.tools import tool
from services.mcp_client import MockMCPClient
import streamlit as st


@st.cache_resource
def get_mcp_client():
    return MockMCPClient()


@tool
def get_bookings_tool() -> str:
    """Retrieve all current user bookings and their status."""
    client = get_mcp_client()
    bookings = client.get_bookings()

    if not bookings:
        return "📋 You have no bookings at this time. Ready to plan your next adventure?"

    result = f"📋 **Your Bookings ({len(bookings)} total):**\n\n"

    for booking_id, booking in bookings.items():
        status_emoji = "✅" if booking['status'] == 'confirmed' else "❌"

        result += f"{status_emoji} **{booking['type'].title()} Booking**\n"
        result += f"• Booking ID: `{booking_id}`\n"
        result += f"• Status: {booking['status'].title()}\n"
        result += f"• Booked: {booking['booking_date'][:10]}\n"

        if booking['type'] == 'flight':
            result += f"• Passengers: {booking['passengers']}\n"
            result += f"• Flight ID: {booking['flight_id']}\n"
        elif booking['type'] == 'hotel':
            result += f"• Check-in: {booking['checkin']}\n"
            result += f"• Check-out: {booking['checkout']}\n"
            result += f"• Guests: {booking['guests']}\n"
            result += f"• Hotel ID: {booking['hotel_id']}\n"

        result += "\n"

    return result


@tool
def cancel_booking_tool(booking_id: str) -> str:
    """Cancel an existing booking using its booking ID.

    Args:
        booking_id: The booking ID to cancel
    """
    client = get_mcp_client()
    result = client.cancel_booking(booking_id)

    if result["success"]:
        return f"✅ **Booking Cancelled Successfully**\n\nBooking ID `{booking_id}` has been cancelled. You should receive a confirmation email shortly."
    else:
        return f"❌ **Cancellation Failed**\n\n{result['message']}"
