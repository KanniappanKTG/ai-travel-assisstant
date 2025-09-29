import random
import time
import uuid
from datetime import datetime, timedelta
from typing import List, Dict, Any


class MockMCPClient:
    """Mock implementation of MCP client for demo purposes"""

    def __init__(self):
        self.bookings_db = {}
        self.knowledge_base = self._initialize_knowledge_base()

    def _initialize_knowledge_base(self) -> List[Dict]:
        """Initialize knowledge base documents"""
        return [
            {
                "content": "Flight cancellation policy: Free cancellation up to 24 hours before departure. Fees apply for later cancellations.",
                "category": "policy",
                "tags": ["cancellation", "flights", "refund"]
            },
            {
                "content": "Hotel booking policy: Free cancellation up to 48 hours before check-in for most properties.",
                "category": "policy",
                "tags": ["hotel", "cancellation", "booking"]
            },
            {
                "content": "Travel insurance covers trip cancellation, medical emergencies, and lost luggage up to specified limits.",
                "category": "insurance",
                "tags": ["insurance", "coverage", "protection"]
            }
        ]

    def search_flights(self, origin: str, destination: str, date: str, passengers: int = 1) -> List[Dict]:
        """Search for flights - Always returns 5 flights with input parameters"""
        print(
            f"Reached MCP_Client to search flights from {origin} to {destination} on {date} for {passengers} passengers")

        airlines = ["Delta", "United", "American", "Southwest", "JetBlue", "Alaska Airlines", "Spirit", "Frontier"]
        aircraft_types = ["Boeing 737", "Airbus A320", "Boeing 777", "Airbus A350", "Boeing 787", "Airbus A321"]

        flights = []
        for i in range(5):
            airline = random.choice(airlines)
            airline_code = airline[:2].upper()

            # Generate realistic departure and arrival times
            dep_hour = random.randint(5, 22)
            dep_minute = random.choice([0, 15, 30, 45])
            departure_time = f"{date} {dep_hour:02d}:{dep_minute:02d}"

            # Calculate arrival based on duration
            duration_hours = random.randint(1, 15)
            duration_minutes = random.choice([0, 15, 30, 45])
            duration = f"{duration_hours}h {duration_minutes}m"

            arrival_hour = (dep_hour + duration_hours + (dep_minute + duration_minutes) // 60) % 24
            arrival_minute = (dep_minute + duration_minutes) % 60
            arrival_time = f"{date} {arrival_hour:02d}:{arrival_minute:02d}"

            stops = random.choice([0, 0, 0, 1, 1, 2])  # More non-stop flights
            base_price = random.randint(150, 800)

            # Adjust price based on stops
            price = base_price + (stops * random.randint(50, 100))

            flights.append({
                "id": f"FL{random.randint(10000, 99999)}",
                "airline": airline,
                "flight_number": f"{airline_code}{random.randint(100, 9999)}",
                "origin": origin.upper(),
                "destination": destination.upper(),
                "departure_date": date,
                "price": price,
                "duration": duration,
                "departure": departure_time,
                "arrival": arrival_time,
                "stops": stops,
                "rating": round(random.uniform(3.8, 5.0), 1),
                "aircraft": random.choice(aircraft_types),
                "passengers": passengers
            })

        # Sort by price
        flights.sort(key=lambda x: x['price'])
        return flights

    def search_hotels(self, destination: str, checkin: str, checkout: str, guests: int = 2) -> List[Dict]:
        """Search for hotels - Always returns 5 hotels with input parameters"""
        print(f"Reached MCP_Client to search hotels in {destination} from {checkin} to {checkout} for {guests} guests")

        hotel_chains = ["Marriott", "Hilton", "Hyatt", "InterContinental", "Four Seasons",
                        "Radisson", "Sheraton", "Westin", "Renaissance", "Holiday Inn"]
        hotel_types = ["Grand Hotel", "Suites", "Resort & Spa", "Downtown", "Plaza",
                       "Garden Inn", "Business Hotel", "Boutique Hotel"]
        locations = ["City Center", "Downtown", "Airport Area", "Beach Front", "Old Town",
                     "Business District", "Historic Quarter", "Waterfront"]

        # Calculate number of nights
        try:
            checkin_date = datetime.strptime(checkin, "%Y-%m-%d")
            checkout_date = datetime.strptime(checkout, "%Y-%m-%d")
            nights = (checkout_date - checkin_date).days
        except:
            nights = 1

        hotels = []
        for i in range(5):
            chain = random.choice(hotel_chains)
            hotel_type = random.choice(hotel_types)
            location = random.choice(locations)

            star_rating = random.choice([3, 3, 4, 4, 4, 5, 5])
            price_per_night = random.randint(80, 500) if star_rating <= 4 else random.randint(300, 1200)

            # Adjust price based on guest count
            if guests > 2:
                price_per_night += (guests - 2) * random.randint(30, 80)

            total_price = price_per_night * nights

            # Generate amenities based on star rating
            all_amenities = [
                "Free WiFi", "Pool", "Gym", "Spa", "Restaurant", "Bar",
                "Free Parking", "Business Center", "Room Service", "Pet Friendly",
                "Airport Shuttle", "Breakfast Included", "Concierge", "Laundry Service"
            ]
            num_amenities = 4 if star_rating == 3 else (6 if star_rating == 4 else 10)
            amenities = random.sample(all_amenities, num_amenities)

            hotels.append({
                "id": f"HT{random.randint(10000, 99999)}",
                "name": f"{chain} {hotel_type}",
                "location": location,
                "destination": destination,
                "checkin": checkin,
                "checkout": checkout,
                "nights": nights,
                "price_per_night": price_per_night,
                "total_price": total_price,
                "guests": guests,
                "star_rating": star_rating,
                "rating": round(random.uniform(3.5, 5.0), 1),
                "amenities": amenities,
                "distance_to_center": f"{random.uniform(0.3, 12.0):.1f} km",
                "rooms_available": random.randint(3, 25)
            })

        # Sort by total price
        hotels.sort(key=lambda x: x['total_price'])
        return hotels

    def book_flight(self, flight_id: str, passengers: int = 1) -> Dict:
        """Book a flight"""
        booking_id = str(uuid.uuid4())[:8].upper()

        self.bookings_db[booking_id] = {
            "type": "flight",
            "flight_id": flight_id,
            "passengers": passengers,
            "status": "confirmed",
            "booking_date": datetime.now().isoformat(),
            "confirmation_code": booking_id
        }

        return {
            "success": True,
            "booking_id": booking_id,
            "confirmation_code": booking_id,
            "status": "confirmed"
        }

    def book_hotel(self, hotel_id: str, checkin: str, checkout: str, guests: int = 2) -> Dict:
        """Book a hotel"""
        booking_id = str(uuid.uuid4())[:8].upper()

        self.bookings_db[booking_id] = {
            "type": "hotel",
            "hotel_id": hotel_id,
            "checkin": checkin,
            "checkout": checkout,
            "guests": guests,
            "status": "confirmed",
            "booking_date": datetime.now().isoformat(),
            "confirmation_code": booking_id
        }

        return {
            "success": True,
            "booking_id": booking_id,
            "confirmation_code": booking_id,
            "status": "confirmed"
        }

    def get_bookings(self) -> Dict:
        """Get all user bookings"""
        return self.bookings_db

    def cancel_booking(self, booking_id: str) -> Dict:
        """Cancel a booking"""
        if booking_id in self.bookings_db:
            self.bookings_db[booking_id]["status"] = "cancelled"
            self.bookings_db[booking_id]["cancelled_date"] = datetime.now().isoformat()
            return {"success": True, "message": "Booking cancelled successfully"}

        return {"success": False, "message": "Booking not found"}

    def search_knowledge_base(self, query: str) -> List[Dict]:
        """Search the knowledge base"""
        query_lower = query.lower()

        relevant_docs = []
        for doc in self.knowledge_base:
            # Simple keyword matching
            content_words = doc["content"].lower().split()
            query_words = query_lower.split()

            matches = sum(1 for word in query_words if word in content_words)
            if matches > 0:
                relevant_docs.append({**doc, "relevance": matches})

        # Sort by relevance
        relevant_docs.sort(key=lambda x: x["relevance"], reverse=True)
        return relevant_docs[:3]