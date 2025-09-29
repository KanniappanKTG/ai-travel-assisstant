from typing import Literal, Dict, Any
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from models.state import TravelState, UserIntent, DecisionType
from agents.travel_agent import TravelToolAgent
from config.settings import LLM_CONFIG
import os
import json


class TravelDecisionGraph:
    """Main decision graph for travel assistance"""

    def __init__(self):
        self.llm = ChatGoogleGenerativeAI(
            model=LLM_CONFIG["model"],
            google_api_key=os.environ["GOOGLE_API_KEY"],
            temperature=0.1,  # Lower temperature for decision making
        )

        self.tool_agent = TravelToolAgent()
        self.graph = self._build_graph()

    def _build_graph(self):
        """Build the decision state graph"""
        workflow = StateGraph(TravelState)

        # Add nodes
        workflow.add_node("analyze_intent", self._analyze_intent)
        workflow.add_node("route_decision", self._route_decision)
        workflow.add_node("use_tools", self._use_tools)
        workflow.add_node("provide_information", self._provide_information)
        workflow.add_node("request_clarification", self._request_clarification)
        workflow.add_node("finalize_response", self._finalize_response)
        workflow.add_node("generate_itinerary", self._generate_itinerary)

        # Set entry point
        workflow.set_entry_point("analyze_intent")

        # Add conditional edges
        workflow.add_conditional_edges(
            "analyze_intent",
            self._should_route,
            {
                "route": "route_decision",
                "direct": "provide_information",
            }
        )

        workflow.add_conditional_edges(
            "route_decision",
            self._decision_router,
            {
                "tools": "use_tools",
                "info": "provide_information",
                "clarify": "request_clarification",
                "generate_itinerary": "generate_itinerary"
            }
        )

        workflow.add_edge("use_tools", "finalize_response")
        workflow.add_edge("provide_information", "finalize_response")
        workflow.add_edge("request_clarification", "finalize_response")
        workflow.add_edge("generate_itinerary", "finalize_response")
        workflow.add_edge("finalize_response", END)

        # Compile with memory
        memory = MemorySaver()
        return workflow.compile(checkpointer=memory)

    def _analyze_intent(self, state: TravelState) -> TravelState:
        """Enhanced intent analysis with better trip planning logic"""
        user_input = state["user_input"]
        conversation_context = "\n".join([f"{m['role']}: {m['content']}" for m in state.get("conversation_history", [])[-10:]])
        extracted_preferences = state.get("extracted_preferences", {})

        # Enhanced intent classification prompt
        intent_classification_prompt = PromptTemplate(
            input_variables=["conversation_history", "user_input","extracted_preferences"],
            template="""
            You are an advanced intent classification assistant for a travel booking system.

            Conversation History: {conversation_history}
            Current User Input: {user_input}
            Previously Extracted Preferences: {extracted_preferences}

            TRIP PLANNING LOGIC:
            - plan_trip: First-time trip planning request (no previous trip discussion)

            BOOKING LOGIC:
            - search_flights: Looking for flight options
            - search_hotels: Looking for hotel options  
            - book_flight: Ready to book a specific flight
            - book_hotel: Ready to book a specific hotel
            - manage_bookings: View/modify existing bookings
            - cancel_booking: Cancel existing reservation

            OTHER INTENTS:
            - general_info: General travel advice/information
            - policy_inquiry: Questions about policies, terms
            - unclear: Intent cannot be determined

            Output ONLY one intent label as plain text.

            Intent:
            """
        )

        try:
            prompt = intent_classification_prompt.format(
                conversation_history=conversation_context,
                user_input=user_input,
                extracted_preferences=json.dumps(extracted_preferences, indent=2)
            )
            result = self.llm.invoke(prompt)
            intent = result.content.strip()
            print("Intent classification LLM response:", intent)
            # Extract preferences for trip-related intents
            preferences = {}
            if intent in ["plan_trip"]:
                preferences = self._extract_trip_preferences(user_input, conversation_context,extracted_preferences)
            elif intent in ["search_flights", "book_flight"]:
                preferences = self._extract_flight_preferences(user_input, conversation_context,extracted_preferences)
            elif intent in ["search_hotels", "book_hotel"]:
                preferences = self._extract_hotel_preferences(user_input, conversation_context, extracted_preferences)

            state["extracted_preferences"] = {**extracted_preferences, **preferences}

            state["user_intent"] = intent
            print(f"Classified intent: {intent}")
            if "extracted_preferences" in state:
                print(f"Extracted preferences: {state['extracted_preferences']}")

        except Exception as e:
            print(f"Error in intent analysis: {e}")
            state["user_intent"] = "unclear"
            state["confidence_score"] = 0.3

        return state

    def _should_route(self, state: TravelState) -> Literal["route", "clarify", "direct", "update_prefs", "generate_itinerary"]:
        """Enhanced routing logic for trip planning"""
        intent = state["user_intent"]
        if intent in [UserIntent.GENERAL_INFO, UserIntent.POLICY_INQUIRY]:
            return "direct"
        else:
            return "route"

    def _extract_trip_preferences(self, user_input: str, conversation_context: str, extracted_preferences: Dict[str,Any]) -> Dict[str, Any]:
        """Use LLM to extract trip preferences from user input"""
        from datetime import date
        today = date.today().isoformat()
        extraction_prompt = PromptTemplate(
            input_variables=["conversation_history", "user_input","extracted_preferences","today"],
            template="""
            You are a trip preference extraction assistant. Extract travel preferences from the user's message.
            Extract flight search details from the user's current request, previous conversation and earlier extracted preferences.
            Prioritize user input first, followed with Previously Extracted Preferences and then consider entire conversation.
        
            Conversation History: {conversation_history}
            Current User Input: {user_input}
            Previously Extracted Preferences: {extracted_preferences}
            Today's Date: {today}

            IMPORTANT: Look for travel information in various forms:
            - "Paris for 3 days" = destination: "Paris", number_of_days: 3
            - "2 weeks in Japan" = destination: "Japan", number_of_days: 14  
            - "weekend trip to Rome" = destination: "Rome", number_of_days: 2
            - "5-day vacation" = number_of_days: 5
            - "going to London next month" = destination: "London"

            Extract the following information if mentioned:
            - destination: specific city/country/region (look for place names)
            - number_of_days: number of days for the trip (convert weeks/weekends appropriately)
            - pace: relaxed, moderate, or fast
            - trip_type: solo, couple, friends, romantic, or family
            - budget_level: budget, mid-range, or luxury
            - interests: list of activities/interests mentioned
            - travel_dates: specific dates if mentioned, should be in YYYY-MM-DD format
            - departure_location: where they're traveling from

            Return ONLY a valid JSON object.

            Examples:
            Input: "I want to go to Paris for two days"
            Output: {{"destination": "Paris", "number_of_days": 2}}

            Input: "Planning a romantic weekend in Rome"
            Output: {{"destination": "Rome", "number_of_days": 2, "trip_type": "romantic"}}
            
            Input: "Help me plan my Paris vacation for 5 days next month with my family"
            Output: {{"destination": "Paris", "number_of_days": 5, "trip_type": "family", "travel_dates": 2025-10-01}}

            JSON Output:
            """
        )

        try:
            prompt = extraction_prompt.format(
                conversation_history=conversation_context,
                user_input=user_input,
                extracted_preferences=json.dumps(extracted_preferences, indent=2),
                today=today
            )
            result = self.llm.invoke(prompt)

            # Clean the response to extract just the JSON
            response_text = result.content.strip()
            print("Trip extraction LLM response:", response_text)
            # Handle cases where LLM might add extra text
            if '{' in response_text:
                json_start = response_text.find('{')
                json_end = response_text.rfind('}') + 1
                json_text = response_text[json_start:json_end]
            else:
                json_text = response_text

            # Parse JSON response
            preferences = json.loads(json_text)

            print(f"Formatted Trip extraction LLM response: {preferences}")  # Debug logging
            return preferences

        except Exception as e:
            print(f"Error extracting preferences: {e}")
            return {}

    def _extract_flight_preferences(self, user_input: str, conversation_context: str, extracted_preferences: Dict[str,Any]) -> Dict[str, Any]:
        """Extract flight search preferences from user input and conversation history"""
        from datetime import date
        today = date.today().isoformat()
        flight_extraction_prompt = PromptTemplate(
            input_variables=["conversation_history", "user_input", "extracted_preferences","today"],
            template="""
            You are a flight search preference extraction assistant. 
            Extract flight search details from the user's current request, previous conversation and earlier extracted preferences.
            Prioritize user input first, followed with Previously Extracted Preferences and then consider entire conversation.

            Conversation History: {conversation_history}
            Current User Input: {user_input}
            Previously Extracted Preferences: {extracted_preferences}
            Today's Date: {today}
            
            IMPORTANT: Look for travel information in various forms:
            - "Paris for 3 days" = destination: "Paris", number_of_days: 3
            - "2 weeks in Japan" = destination: "Japan", number_of_days: 14  
            - "weekend trip to Rome" = destination: "Rome", number_of_days: 2
            - "5-day vacation" = number_of_days: 5
            - "going to London next month" = destination: "London"

            Extract the following information if mentioned:
            - destination: specific city/country/region (look for place names)
            - departure_airport: specific airport if mentioned otherwise default to London
            - arrival_airport: Arrival airport based on destination
            - departure_date: specific dates if mentioned or decide based on checkin_date if available, should be in YYYY-MM-DD format
            - return_dates: specific return dates if mentioned or decide based on checkout_date if available, should be in YYYY-MM-DD format
            - flight_class: economy, premium economy, business, or first, default to economy
            - preferred_airlines: list of airlines if mentioned
            - adults: number of adult passengers, default to 1
            - children: number of child passengers, default to 0
            
            Examples:
            If conversation mentioned "Paris for 5 days" and "family of 2 adults and 2 children":
            {{
                "destination": "Paris",
                "departure_airport": "London",
                "arrival_airport": "Paris",
                "adults": 2,
                "children": 2,
            }}

            JSON Output:
            """
        )

        try:
            prompt = flight_extraction_prompt.format(
                conversation_history=conversation_context,
                user_input=user_input,
                extracted_preferences=json.dumps(extracted_preferences, indent=2),
                today=today
            )
            result = self.llm.invoke(prompt)

            # Clean and parse JSON response
            response_text = result.content.strip()
            print("Flight extraction LLM response:", response_text)
            if '{' in response_text:
                json_start = response_text.find('{')
                json_end = response_text.rfind('}') + 1
                json_text = response_text[json_start:json_end]
            else:
                json_text = response_text

            preferences = json.loads(json_text)
            print(f"Extracted flight preferences: {preferences}")
            return preferences

        except Exception as e:
            print(f"Error extracting flight preferences: {e}")
            return {}

    def _extract_hotel_preferences(self, user_input: str,conversation_context: str, extracted_preferences: Dict[str, Any] = None) -> Dict[str, Any]:
        """Extract hotel search preferences from user input and conversation history"""
        from datetime import date
        today = date.today().isoformat()
        hotel_extraction_prompt = PromptTemplate(
            input_variables=["conversation_history", "user_input", "trip_context", "extracted_preferences","today"],
            template="""
            You are a hotel preference extraction assistant. Extract hotel booking preferences from the user's message.  
            Extract hotel search details from the user's current request, previous conversation, and earlier extracted preferences.  
            Prioritize user input first, followed by Previously Extracted Preferences, and then consider the entire conversation.  
            
            Conversation History: {conversation_history}  
            Current User Input: {user_input}  
            Previously Extracted Preferences: {extracted_preferences} 
            Today's Date: {today}
            
            IMPORTANT: Look for hotel booking information in various forms:  
            - "Need a hotel in Paris for 2 adults, 1 child, 3 nights" → checkin_date: null, checkout_date: null, adults: 2, children: 1, rooms: 1  
            - "Looking for a 4-star hotel in Rome under £150 per night" → star_rating: 4, max_rate_per_night: 150  
            - "Want a Marriott near London Bridge with breakfast included" → hotel_chain: "Marriott", district: "London Bridge", breakfast_included: true  
            - "2 rooms in Tokyo, free cancellation, family trip" → rooms: 2, free_cancellation: true, trip_type: family  
            - "Check-in on 12th June and checkout on 15th June" → checkin_date: "2025-06-12", checkout_date: "2025-06-15"  
            
            Extract the following information if mentioned: 
            - destination: specific city/country/region (look for place names) 
            - checkin_date: specific check-in date if mentioned or decide based on departure_date if available, should be in YYYY-MM-DD format  
            - checkout_date: specific checkout date if mentioned or decide based on return_dates if available, should be in YYYY-MM-DD format  
            - adults: number of adult guests (default 1 if not specified)  
            - children: number of child guests (default 0 if not specified)  
            - rooms: number of rooms requested (default 1 if not specified)  
            - star_rating: desired hotel star rating (e.g., 3.0, 4.0, 5.0)  
            - max_rate_per_night: maximum acceptable rate per night (numeric value)  
            - hotel_amenities: list of amenities requested (e.g., pool, gym, spa, wifi, parking, etc.)  
            - district: preferred district/area/neighborhood if mentioned, else use same value as destination
            - hotel_chain: preferred hotel chain/brand if mentioned (e.g., Hilton, Marriott, Ibis)  
            - rating: minimum guest review rating (e.g., 4.2/5) if mentioned  
            - breakfast_included: true if explicitly requested, otherwise false  
            - free_cancellation: true if explicitly requested, otherwise false  
            - room_type: specific room preference if mentioned (e.g., suite, deluxe, twin, double)  
            
            Return ONLY a valid JSON object.  
            
            Examples:  
            Input: "Looking for a 3-star hotel in Paris for 2 adults, budget £120 per night"  
            Output: {{"destination": "Paris", "adults": 2, "star_rating": 3, "max_rate_per_night": 120,"district": "Paris"}}  
            
            Input: "Need 2 rooms in Rome near Colosseum, check-in 10th July, checkout 15th July, with breakfast"  
            Output: {{"destination": "Rome", "rooms": 2, "district": "Colosseum", "checkin_date": "2025-07-10", "checkout_date": "2025-07-15", "breakfast_included": true}}  
            
            JSON Output:
            """
        )

        try:
            prompt = hotel_extraction_prompt.format(
                conversation_history=conversation_context,
                user_input=user_input,
                extracted_preferences=json.dumps(extracted_preferences, indent=2),
                today=today
            )
            result = self.llm.invoke(prompt)
            print(result)
            response_text = result.content.strip()
            print("Hotel extraction LLM response:", response_text)
            if '{' in response_text:
                json_start = response_text.find('{')
                json_end = response_text.rfind('}') + 1
                json_text = response_text[json_start:json_end]
            else:
                json_text = response_text

            preferences = json.loads(json_text)

            print(f"Hotel flight preferences: {preferences}")
            return preferences
        except Exception as e:
            print(f"Error extracting hotel preferences: {e}")
            return {}

    # def _check_intent_readiness(self, preferences: Dict[str, Any], required_fields: list) -> (bool, list):
    #     """Check if we have enough info for the given intent"""
    #     missing = []
    #
    #     for field in required_fields:
    #         if not preferences.get(field):
    #             missing.append(field)
    #
    #     return len(missing) == 0, missing

    # def _has_existing_itinerary(self, conversation_history: list) -> bool:
    #     """Check if an itinerary was already presented in conversation"""
    #     for msg in conversation_history:
    #         if "Day 1:" in msg.get("content", "") or "itinerary" in msg.get("content", "").lower():
    #             return True
    #     return False

    def _generate_itinerary(self, state: TravelState) -> TravelState:
        """Generate detailed itinerary using LLM"""
        print("Generating itinerary...")
        preferences = state.get("trip_preferences", {})
        user_input = state["user_input"]

        itinerary_prompt = PromptTemplate(
            input_variables=["preferences", "user_request"],
            template="""
            You are an expert travel planner. Create a detailed itinerary based on these preferences:

            Trip Preferences: {preferences}
            User Request: {user_request}

            Create a day-by-day itinerary that includes:
            - Daily activities and attractions
            - Recommended restaurants/dining
            - Transportation suggestions
            - Tips and practical advice
            - Estimated costs if budget level is specified

            Format as a clear, easy-to-read itinerary with day numbers.
            Be specific and actionable.

            Itinerary:
            """
        )

        try:
            prompt = itinerary_prompt.format(
                preferences=json.dumps(preferences, indent=2),
                user_request=user_input
            )

            result = self.llm.invoke(prompt)

            state[
                "final_response"] = result.content + "\n\n💡 **Next steps:** I can help you search for flights and hotels for this trip! Just let me know when you're ready to book."
            state["decision_made"] = True

        except Exception as e:
            state[
                "final_response"] = f"I had trouble generating your itinerary. Let me help you with the details step by step. Error: {str(e)}"
            state["decision_made"] = True

        return state

    # def _generate_summary_and_next_steps(self, preferences: Dict[str, Any]) -> str:
    #     """Generate a summary of current preferences"""
    #     summary = "Great! Here's what I have for your trip:\n\n"
    #
    #     if preferences.get("destination"):
    #         summary += f"📍 **Destination:** {preferences['destination']}\n"
    #     if preferences.get("number_of_days"):
    #         summary += f"📅 **Duration:** {preferences['number_of_days']} days\n"
    #     if preferences.get("trip_type"):
    #         summary += f"👥 **Trip Type:** {preferences['trip_type']}\n"
    #     if preferences.get("pace"):
    #         summary += f"⚡ **Pace:** {preferences['pace']}\n"
    #     if preferences.get("budget_level"):
    #         summary += f"💰 **Budget:** {preferences['budget_level']}\n"
    #     if preferences.get("interests"):
    #         summary += f"🎯 **Interests:** {', '.join(preferences['interests'])}\n"
    #
    #     summary += "\n🚀 **Ready to create your itinerary!** Should I generate a detailed day-by-day plan for you?"
    #
    #     return summary


    # def _generate_clarification_request(self, current_prefs: Dict[str, Any], missing_fields: list) -> str:
    #     """Generate clarification request for missing information"""
    #     response = "I'm excited to help plan your trip! "
    #
    #     if current_prefs:
    #         has_info = False
    #         pref_summary = "Here's what I have so far:\n\n"
    #
    #         if current_prefs.get('destination'):
    #             pref_summary += f"✅ **Destination:** {current_prefs['destination']}\n"
    #             has_info = True
    #         if current_prefs.get('number_of_days'):
    #             pref_summary += f"✅ **Duration:** {current_prefs['number_of_days']} days\n"
    #             has_info = True
    #         if current_prefs.get('trip_type'):
    #             pref_summary += f"✅ **Trip Type:** {current_prefs['trip_type']}\n"
    #             has_info = True
    #         if current_prefs.get('pace'):
    #             pref_summary += f"✅ **Pace:** {current_prefs['pace']}\n"
    #             has_info = True
    #         if current_prefs.get('budget_level'):
    #             pref_summary += f"✅ **Budget:** {current_prefs['budget_level']}\n"
    #             has_info = True
    #         if current_prefs.get('interests'):
    #             pref_summary += f"✅ **Interests:** {', '.join(current_prefs['interests'])}\n"
    #             has_info = True
    #
    #         if has_info:
    #             response += pref_summary
    #
    #     if missing_fields:
    #         response += "\nTo create the perfect itinerary, I still need:\n\n"
    #
    #         field_questions = {
    #             "destination": "📍 **Where would you like to go?** (city, country, or region)",
    #             "number_of_days": "📅 **How many days is your trip?**",
    #             "trip_type": "👥 **Who's traveling?** (solo, couple, friends, family, romantic)",
    #             "pace": "⚡ **What pace do you prefer?** (relaxed, moderate, fast)",
    #             "budget_level": "💰 **What's your budget level?** (budget, mid-range, luxury)"
    #         }
    #
    #         for field in missing_fields:
    #             if field in field_questions:
    #                 response += f"• {field_questions[field]}\n"
    #     else:
    #         # If no missing fields, we should be generating itinerary
    #         response += "\n🚀 **I have everything I need!** Let me create your itinerary now!"
    #
    #     return response

    # [Rest of the methods remain largely the same with minor adjustments]
    def _route_decision(self, state: TravelState) -> TravelState:
        """Make routing decision based on intent analysis"""
        intent = state["user_intent"]
        user_input = state["user_input"]

        # is_ready, missing = False, []
        missing_info = self._check_missing_information_llm(intent, user_input, state["extracted_preferences"],
                                                           state.get("conversation_history", []))
        if intent in ["plan_trip"]:
            if len(missing_info)==0:
                print("All required info present for trip planning.")
                state["next_action"] = "generate_itinerary"
            else:
                print("Missing info detected for trip planning:", missing_info)
                state["next_action"] = DecisionType.CLARIFY
                state["needs_clarification"] = True
                state["missing_info"] = missing_info
            return state
        else:
            tool_requiring_intents = [
                UserIntent.SEARCH_FLIGHTS,
                UserIntent.SEARCH_HOTELS,
                UserIntent.BOOK_FLIGHT,
                UserIntent.BOOK_HOTEL,
                UserIntent.MANAGE_BOOKINGS,
                UserIntent.CANCEL_BOOKING
            ]

            if intent in tool_requiring_intents:

                if missing_info:
                    print("Missing info detected:", missing_info)
                    state["next_action"] = DecisionType.CLARIFY
                    state["needs_clarification"] = True
                else:
                    state["next_action"] = DecisionType.USE_TOOLS
                    state["needs_clarification"] = False
            else:
                state["next_action"] = DecisionType.PROVIDE_INFO
                state["needs_clarification"] = False

            return state

    def _check_missing_information_llm(self, intent: str, user_input: str, preferences: Dict[str, Any], conversation_history: list) -> list:
        """Use LLM to intelligently check for missing information with conversation context"""

        conversation_context = "\n".join([f"{m['role']}: {m['content']}" for m in conversation_history[-8:]])
        preferences_str = json.dumps(preferences, indent=2)
        info_check_prompt = PromptTemplate(
            input_variables=["intent", "user_input", "conversation_history","preferences_str"],
            template="""
                    You are an information completeness checker for travel bookings.

                    Intent: {intent}
                    User Input: {user_input}
                    Conversation History: {conversation_history}
                    Extracted Preferences: {preferences_str}

                    For the given intent, check if we have sufficient information. Return ONLY a JSON list of missing information.

                    Required information by intent:
                    - plan_trip: destination, number_of_days
                    - search_flights/book_flight: departure_airport, arrival_airport, departure_date, return_date, adults, children, flight_class
                    - search_hotels/book_hotel: destination, checkin_date, checkout_date, adults, children, rooms, district  
                    - cancel_booking: booking_id or confirmation_code
                    - manage_bookings: usually no additional info needed

                    Look at both current input AND conversation history for the required information.

                    Return empty list [] if all required info is available.
                    Return list of missing fields like ["departure_city", "travel_date"] if info is missing.

                    JSON Output:
                    """
        )

        try:
            prompt = info_check_prompt.format(
                intent=intent,
                user_input=user_input,
                conversation_history=conversation_context,
                preferences_str=preferences_str
            )

            result = self.llm.invoke(prompt)
            response_text=result.content.strip()
            # Extract JSON from markdown code blocks if present (fallback cleaning)
            if "```json" in response_text:
                response_text = response_text.split("```json")[1].split("```")[0].strip()
            elif "```" in response_text:
                response_text = response_text.split("```")[1].split("```")[0].strip()

            missing_info = json.loads(response_text)
            print("Missing info LLM response:", missing_info)
            return missing_info if isinstance(missing_info, list) else []

        except Exception as e:
            print(f"Error checking missing info: {e}")
            return self._check_missing_information(intent, user_input)

    def _decision_router(self, state: TravelState) -> Literal["tools", "info", "clarify", "generate_itinerary"]:
        """Route based on decision made"""
        if state["needs_clarification"]:
            return "clarify"
        elif state["next_action"] == DecisionType.USE_TOOLS:
            return "tools"
        elif state["next_action"] == "generate_itinerary":
            return "generate_itinerary"
        else:
            return "info"

    def _check_missing_information(self, intent: str, user_input: str) -> list:
        """Fallback method - original logic for missing information check"""
        missing = []

        if intent in [UserIntent.SEARCH_FLIGHTS, UserIntent.BOOK_FLIGHT]:
            if not any(word in user_input for word in ["from", "to", "origin", "destination"]):
                missing.append("departure and destination cities")
            if not any(word in user_input for word in ["date", "when", "on"]):
                missing.append("travel date")

        elif intent in [UserIntent.SEARCH_HOTELS, UserIntent.BOOK_HOTEL]:
            if not any(word in user_input for word in ["in", "at", "destination"]):
                missing.append("destination city")
            if not any(word in user_input for word in ["checkin", "from", "date"]):
                missing.append("check-in and check-out dates")

        elif intent == UserIntent.CANCEL_BOOKING:
            if not any(word in user_input for word in ["booking", "confirmation", "id"]):
                missing.append("booking ID or confirmation code")

        return missing

    def _use_tools(self, state: TravelState) -> TravelState:
        """Execute tools through the tool agent with conversation context"""
        print("Invoking tool agent with input:", state["user_input"])
        print("Extracted preferences:", state.get("extracted_preferences", {}))
        try:
            # Add context about the conversation including history
            context = {
                "intent": state["user_intent"],
                "conversation_history": state.get("conversation_history", []),
                "extracted_preferences": state.get("extracted_preferences", {})
            }

            # Use the tool agent with conversation context
            result = self.tool_agent.execute(state["user_input"], context)
            print("Tool agent result:", result)
            state["final_response"] = result
            state["tools_used"].append("tool_agent")
            state["decision_made"] = True

        except Exception as e:
            state[
                "final_response"] = f"I encountered an issue while processing your request. Please try again or contact support. Error: {str(e)}"
            state["decision_made"] = True

        return state

    def _provide_information(self, state: TravelState) -> TravelState:
        """Provide information without using tools but with conversation context"""
        intent = state["user_intent"]
        user_input = state["user_input"]
        conversation_history = state.get("conversation_history", [])

        try:
            # Build conversation context for the LLM
            context_messages = []

            # Add recent conversation history
            if conversation_history:
                recent_messages = conversation_history[-6:]  # Last 6 messages
                for msg in recent_messages:
                    if msg["role"] == "user":
                        context_messages.append(HumanMessage(content=msg["content"]))
                    else:
                        context_messages.append(AIMessage(content=msg["content"]))

            # Add current query with context
            current_query = HumanMessage(content=f"""
                Based on our conversation history above, please respond to: {user_input}
    
                User Intent: {intent}
    
                Please provide a helpful response that takes into account our previous discussion.
                If it's about trip planning, give advice based on what we've already discussed.
                If it's about policies, provide relevant information.
                Be conversational and reference previous context when relevant.
                """)

            context_messages.append(current_query)
            response = self.llm.invoke(context_messages)
            state["final_response"] = response.content
            state["decision_made"] = True

        except Exception as e:
            state[
                "final_response"] = "I'm here to help with your travel needs! You can ask me to search for flights, find hotels, manage bookings, or get information about our policies."
            state["decision_made"] = True

        return state

    def _request_clarification(self, state: TravelState) -> TravelState:
        """Enhanced clarification with LLM-generated responses"""
        intent = state["user_intent"]
        missing_info = state.get("missing_info", [])
        print("Requesting clarification for missing info:", missing_info)
        # Use LLM for more natural clarification requests
        if missing_info:
            clarification_prompt = PromptTemplate(
                input_variables=["intent", "missing_info"],
                template="""
                    Generate a friendly clarification request for a travel assistant.
    
                    Intent: {intent}
                    Missing Information: {missing_info}
    
                    Create a natural, helpful message asking for the missing information.
                    Be specific about what's needed and why.
                    Use emojis and formatting to make it engaging.
    
                    Clarification Request:
                    """
            )

            try:
                prompt = clarification_prompt.format(
                    intent=intent,
                    missing_info=", ".join(missing_info)
                )

                result = self.llm.invoke(prompt)
                state["final_response"] = result.content

            except Exception as e:
                print(f"Error generating clarification prompt: {e}")
                # Fallback to default messages
                self._generate_default_clarification(state)
        else:
            self._generate_default_clarification(state)

        state["needs_clarification"] = True
        state["decision_made"] = True
        return state

    def _generate_default_clarification(self, state: TravelState):
        """Generate default clarification messages with context awareness"""
        intent = state["user_intent"]
        conversation_history = state.get("conversation_history", [])

        # For flight searches, extract what we know from conversation
        if intent == UserIntent.SEARCH_FLIGHTS:
            flight_prefs = self._extract_flight_preferences(state["user_input"], conversation_history)

            response = "I'd love to help you find flights! "

            # Show what we already know
            if flight_prefs.get("destination"):
                response += f"I see you're planning to visit **{flight_prefs['destination']}**"
                if flight_prefs.get("passengers_adults") or flight_prefs.get("passengers_children"):
                    adults = flight_prefs.get("passengers_adults", 0)
                    children = flight_prefs.get("passengers_children", 0)
                    total = adults + children
                    response += f" with {adults} adult{'s' if adults != 1 else ''}"
                    if children > 0:
                        response += f" and {children} child{'ren' if children != 1 else ''}"
                    response += f" (total {total} passengers)"
                response += ". "

            response += "\n\nTo search for the perfect flights, I still need:\n"

            missing = flight_prefs.get("missing_info", [])
            if "departure_location" in missing:
                response += "• ✈️ **Where are you flying from?** (Your departure city)\n"
            if "travel_dates" in missing:
                response += "• 📅 **When would you like to travel?** (Specific travel dates)\n"
            if not flight_prefs.get("passengers_adults") and not flight_prefs.get("passengers_children"):
                response += "• 👥 **How many passengers?** (Adults and children)\n"

        # For hotel searches
        elif intent == UserIntent.SEARCH_HOTELS:
            hotel_prefs = self._extract_hotel_preferences(state["user_input"], conversation_history)

            response = "I can help you find the perfect hotel! "

            # Show what we already know
            if hotel_prefs.get("destination"):
                response += f"I see you're looking for accommodation in **{hotel_prefs['destination']}**"
                if hotel_prefs.get("total_guests"):
                    response += f" for {hotel_prefs['total_guests']} guests"
                if hotel_prefs.get("budget_level"):
                    response += f" with a **{hotel_prefs['budget_level']}** budget"
                response += ". "

            response += "\n\nTo find the best hotel options, I still need:\n"

            missing = hotel_prefs.get("missing_info", [])
            if "checkin_date" in missing:
                response += "• 📅 **Check-in date?**\n"
            if "checkout_date" in missing:
                response += "• 📅 **Check-out date?**\n"
            if "guests" in missing and not hotel_prefs.get("total_guests"):
                response += "• 👥 **How many guests?**\n"

        else:
            # Default clarification messages for other intents
            clarification_messages = {
                UserIntent.BOOK_FLIGHT: "To book your flight, I need:\n• The flight ID from your search results\n• Number of passengers\n\nIf you haven't searched yet, please let me know your travel details first!",

                UserIntent.BOOK_HOTEL: "To book your hotel, I need:\n• The hotel ID from your search results\n• Check-in and check-out dates\n• Number of guests\n\nIf you haven't searched yet, please let me know your destination first!",

                UserIntent.CANCEL_BOOKING: "To cancel your booking, I need:\n• Your booking ID or confirmation code\n\nYou can find this in your confirmation email or by asking me to show your bookings.",

                UserIntent.UNCLEAR: "I'm here to help with all your travel needs! I can:\n• 🗺️ Help plan trips\n• ✈️ Search and book flights\n• 🏨 Find and reserve hotels\n• 📋 Manage your bookings\n• ❓ Answer policy questions\n\nWhat would you like to do?"
            }

            response = clarification_messages.get(
                intent,
                "Could you provide a bit more detail about what you'd like to do? I'm here to help with flights, hotels, bookings, and travel planning!"
            )

        state["final_response"] = response

    def _finalize_response(self, state: TravelState) -> TravelState:
        """Finalize the response and clean up state"""
        if not state["final_response"]:
            state[
                "final_response"] = "I apologize, but I couldn't generate a proper response. Please try rephrasing your request."

        # Add helpful suggestions based on intent and context
        if state["user_intent"] == "plan_trip" and not state["needs_clarification"]:
            if not state.get("has_existing_itinerary", False):
                state[
                    "final_response"] += "\n\n💡 **Next steps:** Once you decide on dates and destinations, I can search for flights and hotels for you!"

        elif state["user_intent"] in [UserIntent.SEARCH_FLIGHTS, UserIntent.SEARCH_HOTELS] and state.get("tools_used"):
            state[
                "final_response"] += "\n\n💡 **Ready to book?** Just let me know which option you'd like and I'll handle the booking for you!"

        return state


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    agent = TravelDecisionGraph()
    initial_state = TravelState(
                    user_input="Search hotel for my paris trip next month for a week",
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
    config = {"configurable": {"thread_id": 1}}
    final_state = agent.graph.invoke(initial_state,config)
    print(final_state["final_response"])