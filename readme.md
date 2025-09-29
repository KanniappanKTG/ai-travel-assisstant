### Installation & Running

Install dependencies:
```bash
pip install -r requirements.txt
```

Run the application:
```bash
streamlit run main.py
```

### Key Architecture Features:

1. **LangGraph State Management**: 
   - `TravelDecisionGraph` orchestrates the entire conversation flow
   - Conditional routing based on intent analysis
   - Memory persistence across conversations

2. **Limited Tool Agent**:
   - `create_tool_calling_agent` with restricted iterations
   - Tools can be called directly but controlled by decision graph
   - Prevents infinite tool loops

3. **Separation of Concerns**:
   - Decision making in LangGraph
   - Tool execution in LangChain agent  
   - Mock services isolated in separate module
   - Clean state management

4. **Conversational Q&A Interface**:
   - Pure chat interface with no dropdowns
   - Intent recognition from natural language
   - Context-aware responses
   - Progressive clarification when needed

The system intelligently decides when to use tools vs. provide information directly, giving you full control over the decision-making process while allowing the LLM access to necessary tools for searches and bookings.
