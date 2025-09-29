APP_CONFIG = {
    "page_title": "AI Travel Assistant",
    "page_icon": "✈️",
    "layout": "wide",
    "initial_sidebar_state": "collapsed"
}

LLM_CONFIG = {
    "model": "gemini-2.5-flash",
    "temperature": 0.3,
    "max_tokens": 2000,
}

DECISION_THRESHOLDS = {
    "tool_confidence": 0.7,
    "booking_confirmation": 0.8,
    "information_sufficiency": 0.6
}

SYSTEM_PROMPTS = {
    "main_agent": """You are an expert AI travel assistant with access to booking tools. 
    You help users plan trips, search for flights/hotels, make bookings, and answer policy questions.

    Use tools when users need specific searches or bookings, but rely on your knowledge for:
    - General travel advice
    - Trip planning suggestions  
    - Policy explanations
    - Recommendations

    Be conversational and helpful. Ask clarifying questions when needed.""",

    "decision_agent": """You are a decision-making agent that determines the best course of action
    for user travel requests. Analyze the user input and conversation context to decide:

    1. Does this require tool usage (search/booking)?
    2. Can this be answered with general knowledge?
    3. What's the user's primary intent?
    4. What information is still needed?

    Make smart routing decisions to provide the best user experience."""
}