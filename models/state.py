from typing import Dict, List, Any, Optional, Literal

from pydantic import BaseModel
from typing_extensions import TypedDict

class TravelState(TypedDict):
    """Main state for the travel planning system"""
    user_input: str
    conversation_history: List[Dict[str, str]]
    user_intent: str
    trip_details: Dict[str, Any]
    search_results: List[Dict[str, Any]]
    booking_status: Dict[str, Any]
    tools_used: List[str]
    decision_made: bool
    needs_clarification: bool
    final_response: str
    confidence_score: float
    next_action: str
    trip_preferences: Dict[str, Any]
    extracted_preferences: Dict[str, Any]
    has_existing_itinerary: bool
    missing_info: list
    should_generate_itinerary: bool


class UserIntent:
    """User intent classifications"""
    PLAN_TRIP = "plan_trip"
    SEARCH_FLIGHTS = "search_flights"
    SEARCH_HOTELS = "search_hotels"
    BOOK_FLIGHT = "book_flight"
    BOOK_HOTEL = "book_hotel"
    MANAGE_BOOKINGS = "manage_bookings"
    CANCEL_BOOKING = "cancel_booking"
    GENERAL_INFO = "general_info"
    POLICY_INQUIRY = "policy_inquiry"
    UNCLEAR = "unclear"

class DecisionType:
    """Decision types for the state graph"""
    USE_TOOLS = "use_tools"
    PROVIDE_INFO = "provide_info"
    CLARIFY = "clarify"
    COMPLETE = "complete"


class TripPreferences(BaseModel):
    destination: str
    number_of_days: int
    checkin_date: Optional[str]
    checkout_date: Optional[str]
    adults: int
    children: int
    rooms: int
    star_rating: float
    max_rate_per_night: float
    hotel_amenities: List[str]
    district: Optional[str]
    hotel_chain: Optional[str]
    rating: float
    breakfast_included: bool
    free_cancellation: bool
    room_type: Optional[str]
    flight_class: str
    preferred_airlines: List[str]
    departure_airport: str
    arrival_airport: str
    departure_date: str
    return_date: Optional[str]
    flexible_dates: bool
    num_passengers: int
    luggage_count: int
    pace: str  # relaxed, moderate, fast
    trip_type: str  # solo, couple, friends,romantic, family
    budget_level: str
    hotel_name: Optional[str]