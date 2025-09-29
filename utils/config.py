import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
    MODEL_NAME = "gemini-1.5-flash"

    # MCP Server URLs (mock for this implementation)
    FLIGHT_SERVER_URL = "http://localhost:8001/flights"
    HOTEL_SERVER_URL = "http://localhost:8002/hotels"
    BANKING_SERVER_URL = "http://localhost:8003/banking"

    # File paths
    MOCK_FLIGHTS_PATH = "data/mock_flights.json"
    MOCK_HOTELS_PATH = "data/mock_hotels.json"
    TRAVEL_BENEFITS_PATH = "data/travel_benefits.json"