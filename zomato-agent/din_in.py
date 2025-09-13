import os
import json
import requests
from datetime import datetime, timedelta
from typing import TypedDict, List, Dict, Any, Optional
from dataclasses import dataclass

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode

# Data structures
@dataclass
class Restaurant:
    id: str
    name: str
    cuisine: str
    location: str
    rating: float
    price_range: str
    phone: str
    image_url: str = ""
    
@dataclass
class ReservationRequest:
    restaurant_id: str
    date: str
    time: str
    party_size: int
    customer_name: str
    customer_phone: str
    special_requests: str = ""

class AgentState(TypedDict):
    messages: List[Any]
    location: Optional[str]
    cuisine_preference: Optional[str]
    date: Optional[str]
    time: Optional[str]
    party_size: Optional[int]
    budget: Optional[str]
    restaurants: List[Restaurant]
    selected_restaurant: Optional[Restaurant]
    reservation_request: Optional[ReservationRequest]
    customer_name: Optional[str]
    customer_phone: Optional[str]
    conversation_stage: str  # search, select, book, confirm

class ZomatoAPI:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://developers.zomato.com/api/v2.1"
        self.headers = {
            "user-key": api_key,
            "Content-Type": "application/json"
        }
    
    def search_restaurants(self, location: str, cuisine: str = "", count: int = 5) -> List[Restaurant]:
        """Search for restaurants using Zomato API"""
        try:
            # First get location details
            location_url = f"{self.base_url}/locations"
            location_params = {"query": location}
            
            location_response = requests.get(location_url, headers=self.headers, params=location_params)
            
            if location_response.status_code != 200:
                # Mock data for demonstration
                return self._get_mock_restaurants(location, cuisine)
            
            location_data = location_response.json()
            
            if not location_data.get("location_suggestions"):
                return self._get_mock_restaurants(location, cuisine)
            
            entity_id = location_data["location_suggestions"][0]["entity_id"]
            entity_type = location_data["location_suggestions"][0]["entity_type"]
            
            # Search restaurants
            search_url = f"{self.base_url}/search"
            search_params = {
                "entity_id": entity_id,
                "entity_type": entity_type,
                "count": count,
                "sort": "rating",
                "order": "desc"
            }
            
            if cuisine:
                # Get cuisine ID (simplified - in real implementation, you'd map cuisine names to IDs)
                search_params["cuisines"] = cuisine
            
            search_response = requests.get(search_url, headers=self.headers, params=search_params)
            
            if search_response.status_code == 200:
                data = search_response.json()
                restaurants = []
                
                for item in data.get("restaurants", []):
                    restaurant_data = item["restaurant"]
                    restaurant = Restaurant(
                        id=str(restaurant_data["id"]),
                        name=restaurant_data["name"],
                        cuisine=restaurant_data["cuisines"],
                        location=restaurant_data["location"]["address"],
                        rating=float(restaurant_data["user_rating"]["aggregate_rating"]),
                        price_range=f"₹{restaurant_data['average_cost_for_two']} for two",
                        phone=restaurant_data.get("phone_numbers", "Not available"),
                        image_url=restaurant_data.get("featured_image", "")
                    )
                    restaurants.append(restaurant)
                
                return restaurants
            else:
                return self._get_mock_restaurants(location, cuisine)
                
        except Exception as e:
            print(f"API Error: {e}")
            return self._get_mock_restaurants(location, cuisine)
    
    def _get_mock_restaurants(self, location: str, cuisine: str) -> List[Restaurant]:
        """Fallback mock data when API is not available"""
        mock_restaurants = [
            Restaurant(
                id="1",
                name="The Great Kabab Factory",
                cuisine="North Indian, Mughlai",
                location=f"Mall Road, {location}",
                rating=4.5,
                price_range="₹1200 for two",
                phone="+91-141-1234567"
            ),
            Restaurant(
                id="2", 
                name="Spice Court",
                cuisine="Rajasthani, Indian",
                location=f"MI Road, {location}",
                rating=4.3,
                price_range="₹800 for two",
                phone="+91-141-2345678"
            ),
            Restaurant(
                id="3",
                name="Handi Restaurant",
                cuisine="North Indian, Chinese",
                location=f"Raja Park, {location}",
                rating=4.2,
                price_range="₹600 for two", 
                phone="+91-141-3456789"
            ),
            Restaurant(
                id="4",
                name="Peacock Rooftop Restaurant",
                cuisine="Continental, Italian",
                location=f"Hathroi Fort, {location}",
                rating=4.4,
                price_range="₹1500 for two",
                phone="+91-141-4567890"
            ),
            Restaurant(
                id="5",
                name="Chokhi Dhani",
                cuisine="Rajasthani, Traditional",
                location=f"Tonk Road, {location}",
                rating=4.6,
                price_range="₹900 for two",
                phone="+91-141-5678901"
            )
        ]
        
        if cuisine:
            # Filter by cuisine preference
            filtered = [r for r in mock_restaurants if cuisine.lower() in r.cuisine.lower()]
            return filtered if filtered else mock_restaurants[:3]
        
        return mock_restaurants

class RestaurantReservationAgent:
    def __init__(self, zomato_api_key: str, openai_api_key: str):
        self.zomato_api = ZomatoAPI(zomato_api_key)
        self.llm = ChatOpenAI(api_key=openai_api_key, model="gpt-4", temperature=0.7)
        self.graph = self._create_graph()
    
    def _create_graph(self) -> StateGraph:
        """Create the LangGraph workflow"""
        
        # Define the graph
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("understand_request", self._understand_request)
        workflow.add_node("search_restaurants", self._search_restaurants)
        workflow.add_node("present_options", self._present_options)
        workflow.add_node("handle_selection", self._handle_selection)
        workflow.add_node("collect_booking_details", self._collect_booking_details)
        workflow.add_node("make_reservation", self._make_reservation)
        workflow.add_node("confirm_booking", self._confirm_booking)
        
        # Define edges
        workflow.set_entry_point("understand_request")
        
        workflow.add_conditional_edges(
            "understand_request",
            self._route_after_understanding,
            {
                "search": "search_restaurants",
                "clarify": "understand_request",
                "end": END
            }
        )
        
        workflow.add_edge("search_restaurants", "present_options")
        
        workflow.add_conditional_edges(
            "present_options", 
            self._route_after_presentation,
            {
                "wait_selection": "handle_selection",
                "new_search": "search_restaurants",
                "end": END
            }
        )
        
        workflow.add_conditional_edges(
            "handle_selection",
            self._route_after_selection,
            {
                "collect_details": "collect_booking_details",
                "present_options": "present_options",
                "end": END
            }
        )
        
        workflow.add_conditional_edges(
            "collect_booking_details",
            self._route_after_details,
            {
                "make_reservation": "make_reservation",
                "collect_more": "collect_booking_details",
                "end": END
            }
        )
        
        workflow.add_edge("make_reservation", "confirm_booking")
        workflow.add_edge("confirm_booking", END)
        
        return workflow.compile()
    
    def _understand_request(self, state: AgentState) -> AgentState:
        """Understand user's initial request and extract relevant information"""
        
        system_prompt = """You are a helpful restaurant reservation assistant. 
        Analyze the user's message and extract:
        - Location (city/area)
        - Cuisine preference (if any)
        - Date and time preference
        - Party size
        - Budget range (if mentioned)
        
        If information is missing, prepare to ask clarifying questions.
        Respond in a friendly, conversational manner."""
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=state["messages"][-1].content)
        ]
        
        response = self.llm.invoke(messages)
        
        # Extract information using LLM
        extraction_prompt = f"""
        Extract structured information from this restaurant request: "{state['messages'][-1].content}"
        
        Return a JSON object with these fields (use null if not mentioned):
        {{
            "location": "extracted location",
            "cuisine_preference": "extracted cuisine",
            "date": "extracted date",
            "time": "extracted time", 
            "party_size": extracted_number_or_null,
            "budget": "extracted budget range"
        }}
        """
        
        extraction_response = self.llm.invoke([HumanMessage(content=extraction_prompt)])
        
        try:
            extracted_data = json.loads(extraction_response.content)
            
            state.update({
                "location": extracted_data.get("location"),
                "cuisine_preference": extracted_data.get("cuisine_preference"),
                "date": extracted_data.get("date"),
                "time": extracted_data.get("time"),
                "party_size": extracted_data.get("party_size"),
                "budget": extracted_data.get("budget"),
                "conversation_stage": "search"
            })
        except:
            # If extraction fails, set conversation stage to clarify
            state["conversation_stage"] = "clarify"
        
        state["messages"].append(AIMessage(content=response.content))
        return state
    
    def _search_restaurants(self, state: AgentState) -> AgentState:
        """Search for restaurants based on user preferences"""
        
        location = state.get("location", "Jaipur")  # Default to Jaipur
        cuisine = state.get("cuisine_preference", "")
        
        restaurants = self.zomato_api.search_restaurants(location, cuisine)
        state["restaurants"] = restaurants
        state["conversation_stage"] = "present"
        
        return state
    
    def _present_options(self, state: AgentState) -> AgentState:
        """Present restaurant options to user"""
        
        restaurants = state.get("restaurants", [])
        
        if not restaurants:
            message = "I couldn't find any restaurants matching your criteria. Could you try a different location or cuisine?"
            state["messages"].append(AIMessage(content=message))
            state["conversation_stage"] = "clarify"
            return state
        
        # Format restaurant options
        options_text = "Here are some great restaurant options for you:\n\n"
        
        for i, restaurant in enumerate(restaurants, 1):
            options_text += f"{i}. **{restaurant.name}**\n"
            options_text += f"   Cuisine: {restaurant.cuisine}\n"
            options_text += f"   Location: {restaurant.location}\n"
            options_text += f"   Rating: ⭐ {restaurant.rating}/5\n"
            options_text += f"   Price: {restaurant.price_range}\n"
            options_text += f"   Phone: {restaurant.phone}\n\n"
        
        options_text += "Please let me know which restaurant you'd like to book (just say the number) or ask for more options!"
        
        state["messages"].append(AIMessage(content=options_text))
        state["conversation_stage"] = "select"
        
        return state
    
    def _handle_selection(self, state: AgentState) -> AgentState:
        """Handle restaurant selection from user"""
        
        last_message = state["messages"][-1].content.lower()
        restaurants = state.get("restaurants", [])
        
        # Try to extract selection number
        for i in range(1, len(restaurants) + 1):
            if str(i) in last_message or f"option {i}" in last_message:
                state["selected_restaurant"] = restaurants[i-1]
                state["conversation_stage"] = "book"
                
                response = f"Great choice! You've selected **{restaurants[i-1].name}**.\n\n"
                response += "Now I need a few details to make your reservation:\n"
                response += "- What date would you like to dine? (e.g., 'tomorrow', 'Sept 15', 'next Friday')\n"
                response += "- What time would you prefer?\n"
                response += "- How many people will be dining?\n"
                response += "- Your name and phone number for the reservation"
                
                state["messages"].append(AIMessage(content=response))
                return state
        
        # If no clear selection found
        response = "I didn't catch which restaurant you'd like to select. Please tell me the number (1, 2, 3, etc.) of your preferred restaurant."
        state["messages"].append(AIMessage(content=response))
        state["conversation_stage"] = "select"
        
        return state
    
    def _collect_booking_details(self, state: AgentState) -> AgentState:
        """Collect booking details from user"""
        
        last_message = state["messages"][-1].content
        
        # Use LLM to extract booking details
        extraction_prompt = f"""
        Extract booking details from: "{last_message}"
        
        Current state:
        - Date: {state.get('date', 'Not provided')}
        - Time: {state.get('time', 'Not provided')} 
        - Party size: {state.get('party_size', 'Not provided')}
        - Customer name: {state.get('customer_name', 'Not provided')}
        - Customer phone: {state.get('customer_phone', 'Not provided')}
        
        Return JSON with any newly provided information:
        {{
            "date": "extracted date or null",
            "time": "extracted time or null",
            "party_size": extracted_number_or_null,
            "customer_name": "extracted name or null",
            "customer_phone": "extracted phone or null"
        }}
        """
        
        extraction_response = self.llm.invoke([HumanMessage(content=extraction_prompt)])
        
        try:
            extracted = json.loads(extraction_response.content)
            
            # Update state with new information
            for key, value in extracted.items():
                if value and value != "null":
                    state[key] = value
            
            # Check if we have all required information
            required_fields = ["date", "time", "party_size", "customer_name", "customer_phone"]
            missing_fields = [field for field in required_fields if not state.get(field)]
            
            if missing_fields:
                missing_text = ", ".join(missing_fields).replace("_", " ")
                response = f"Thanks! I still need: {missing_text}. Could you provide these details?"
                state["messages"].append(AIMessage(content=response))
                state["conversation_stage"] = "collect_more"
            else:
                state["conversation_stage"] = "ready_to_book"
                
        except:
            response = "I couldn't understand all the details. Could you please provide your preferred date, time, party size, name, and phone number?"
            state["messages"].append(AIMessage(content=response))
            state["conversation_stage"] = "collect_more"
        
        return state
    
    def _make_reservation(self, state: AgentState) -> AgentState:
        """Make the actual reservation"""
        
        restaurant = state["selected_restaurant"]
        
        # Create reservation request
        reservation = ReservationRequest(
            restaurant_id=restaurant.id,
            date=state["date"],
            time=state["time"], 
            party_size=state["party_size"],
            customer_name=state["customer_name"],
            customer_phone=state["customer_phone"]
        )
        
        state["reservation_request"] = reservation
        
        # In a real implementation, you would make API call to restaurant's booking system
        # For now, we'll simulate a successful booking
        
        confirmation_id = f"RES{datetime.now().strftime('%Y%m%d%H%M%S')}"
        
        response = f"""
🎉 **Reservation Confirmed!**

**Confirmation Details:**
- Confirmation ID: {confirmation_id}
- Restaurant: {restaurant.name}
- Date: {reservation.date}
- Time: {reservation.time}
- Party Size: {reservation.party_size} people
- Name: {reservation.customer_name}
- Phone: {reservation.customer_phone}

**Restaurant Contact:** {restaurant.phone}
**Address:** {restaurant.location}

Please arrive 15 minutes early. If you need to modify or cancel, please call the restaurant directly.

Enjoy your dining experience! 🍽️
        """
        
        state["messages"].append(AIMessage(content=response))
        state["conversation_stage"] = "confirmed"
        
        return state
    
    def _confirm_booking(self, state: AgentState) -> AgentState:
        """Final confirmation and end conversation"""
        
        response = "Is there anything else I can help you with regarding your reservation or would you like to make another booking?"
        state["messages"].append(AIMessage(content=response))
        
        return state
    
    # Routing functions
    def _route_after_understanding(self, state: AgentState) -> str:
        stage = state.get("conversation_stage", "clarify")
        if stage == "search":
            return "search"
        elif stage == "clarify":
            return "clarify" 
        else:
            return "end"
    
    def _route_after_presentation(self, state: AgentState) -> str:
        return "wait_selection"
    
    def _route_after_selection(self, state: AgentState) -> str:
        stage = state.get("conversation_stage", "end")
        if stage == "book":
            return "collect_details"
        elif stage == "select":
            return "present_options"
        else:
            return "end"
    
    def _route_after_details(self, state: AgentState) -> str:
        stage = state.get("conversation_stage", "end")
        if stage == "ready_to_book":
            return "make_reservation"
        elif stage == "collect_more":
            return "collect_more"
        else:
            return "end"
    
    def process_message(self, message: str) -> str:
        """Process a user message and return agent response"""
        
        initial_state = {
            "messages": [HumanMessage(content=message)],
            "location": None,
            "cuisine_preference": None, 
            "date": None,
            "time": None,
            "party_size": None,
            "budget": None,
            "restaurants": [],
            "selected_restaurant": None,
            "reservation_request": None,
            "customer_name": None,
            "customer_phone": None,
            "conversation_stage": "understand"
        }
        
        # Run the graph
        result = self.graph.invoke(initial_state)
        
        # Return the last AI message
        ai_messages = [msg for msg in result["messages"] if isinstance(msg, AIMessage)]
        return ai_messages[-1].content if ai_messages else "I'm sorry, I couldn't process your request."

# Usage example
def main():
    # Initialize the agent
    # You'll need to set your API keys
    zomato_api_key = "YOUR_ZOMATO_API_KEY"  # Get from https://developers.zomato.com/api
    openai_api_key = "YOUR_OPENAI_API_KEY"
    
    agent = RestaurantReservationAgent(zomato_api_key, openai_api_key)
    
    # Interactive conversation loop
    print("🍽️ Restaurant Reservation Assistant")
    print("Hi! I can help you find and book restaurants. What are you looking for?")
    print("(Type 'quit' to exit)")
    
    conversation_state = {
        "messages": [],
        "location": None,
        "cuisine_preference": None,
        "date": None, 
        "time": None,
        "party_size": None,
        "budget": None,
        "restaurants": [],
        "selected_restaurant": None,
        "reservation_request": None,
        "customer_name": None,
        "customer_phone": None,
        "conversation_stage": "understand"
    }
    
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() == 'quit':
            break
            
        # Add user message to conversation
        conversation_state["messages"].append(HumanMessage(content=user_input))
        
        # Process with the graph
        try:
            result = agent.graph.invoke(conversation_state)
            conversation_state = result
            
            # Get the last AI response
            ai_messages = [msg for msg in result["messages"] if isinstance(msg, AIMessage)]
            if ai_messages:
                response = ai_messages[-1].content
                print(f"\nAgent: {response}")
            
        except Exception as e:
            print(f"Error: {e}")
            print("Sorry, I encountered an error. Please try again.")

if __name__ == "__main__":
    main()