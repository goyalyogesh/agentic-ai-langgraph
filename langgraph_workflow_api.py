# Travel Booking Workflow with LangGraph
# Run this in a Jupyter Notebook with OpenAI API access via .env file

import os
import json
import requests
from datetime import datetime, timedelta
from typing import Dict, List, Optional, TypedDict
from dataclasses import dataclass
import asyncio
from dotenv import load_dotenv

# LangGraph and LangChain imports
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage

# Load environment variables
load_dotenv()

# Initialize OpenAI client
llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=os.getenv("OPENAI_API_KEY"),
    temperature=0.1
)

# Data structures
@dataclass
class TravelRequest:
    departure_city: str
    destination_city: str
    departure_date: str
    return_date: str
    passengers: int = 1

@dataclass
class ComplianceRules:
    max_budget_flight: float = 1000.0
    max_budget_hotel: float = 200.0  # per night
    preferred_class: str = "economy"  # economy, business, first
    min_hotel_rating: float = 3.5

@dataclass
class FlightOption:
    flight_id: str
    airline: str
    departure_time: str
    arrival_time: str
    price: float
    class_type: str
    duration_minutes: int

@dataclass
class HotelOption:
    hotel_id: str
    name: str
    rating: float
    price_per_night: float
    amenities: List[str]
    location: str

# State definition for LangGraph
class TravelState(TypedDict):
    request: Optional[TravelRequest]
    compliance_rules: Optional[ComplianceRules]
    raw_flights: List[FlightOption]
    raw_hotels: List[HotelOption]
    filtered_flights: List[FlightOption]
    filtered_hotels: List[HotelOption]
    top_options: Dict
    user_selection: Optional[Dict]
    booking_confirmation: Optional[Dict]
    messages: List[BaseMessage]
    error: Optional[str]

class TravelBookingWorkflow:
    def __init__(self):
        self.compliance_rules = ComplianceRules()
        self.workflow = self._create_workflow()
    
    def _create_workflow(self) -> StateGraph:
        """Create the LangGraph workflow"""
        workflow = StateGraph(TravelState)
        
        # Add nodes
        workflow.add_node("parse_request", self.parse_travel_request)
        workflow.add_node("search_flights", self.search_flights)
        workflow.add_node("search_hotels", self.search_hotels)
        workflow.add_node("apply_compliance", self.apply_compliance_filter)
        workflow.add_node("rank_options", self.rank_options)
        workflow.add_node("human_approval", self.get_human_approval)
        workflow.add_node("book_travel", self.book_selected_options)
        workflow.add_node("send_confirmation", self.send_confirmation)
        
        # Define the flow
        workflow.set_entry_point("parse_request")
        workflow.add_edge("parse_request", "search_flights")
        workflow.add_edge("search_flights", "search_hotels")
        workflow.add_edge("search_hotels", "apply_compliance")
        workflow.add_edge("apply_compliance", "rank_options")
        workflow.add_edge("rank_options", "human_approval")
        workflow.add_edge("human_approval", "book_travel")
        workflow.add_edge("book_travel", "send_confirmation")
        workflow.add_edge("send_confirmation", END)
        
        return workflow.compile()
    
    def parse_travel_request(self, state: TravelState) -> TravelState:
        """Parse and validate travel request"""
        try:
            # This would typically parse user input
            # For demo, we'll use a sample request
            request = TravelRequest(
                departure_city="New York",
                destination_city="London",
                departure_date="2024-06-15",
                return_date="2024-06-22",
                passengers=1
            )
            
            state["request"] = request
            state["compliance_rules"] = self.compliance_rules
            state["messages"].append(
                AIMessage(content=f"Parsed travel request: {request.departure_city} to {request.destination_city}")
            )
            
        except Exception as e:
            state["error"] = f"Failed to parse request: {str(e)}"
        
        return state
    
    def search_flights(self, state: TravelState) -> TravelState:
        """Search for flights using third-party API (simulated)"""
        try:
            # Simulate API call to flight search service
            # In production, this would call actual APIs like Amadeus, Skyscanner, etc.
            
            mock_flights = [
                FlightOption(
                    flight_id="BA123",
                    airline="British Airways",
                    departure_time="08:00",
                    arrival_time="19:30",
                    price=750.00,
                    class_type="economy",
                    duration_minutes=450
                ),
                FlightOption(
                    flight_id="VS456",
                    airline="Virgin Atlantic",
                    departure_time="14:15",
                    arrival_time="01:45+1",
                    price=680.00,
                    class_type="economy",
                    duration_minutes=435
                ),
                FlightOption(
                    flight_id="AA789",
                    airline="American Airlines",
                    departure_time="22:30",
                    arrival_time="09:15+1",
                    price=1200.00,
                    class_type="business",
                    duration_minutes=425
                ),
                FlightOption(
                    flight_id="DL101",
                    airline="Delta",
                    departure_time="11:00",
                    arrival_time="22:30",
                    price=820.00,
                    class_type="economy",
                    duration_minutes=450
                )
            ]
            
            state["raw_flights"] = mock_flights
            state["messages"].append(
                AIMessage(content=f"Found {len(mock_flights)} flight options")
            )
            
        except Exception as e:
            state["error"] = f"Flight search failed: {str(e)}"
        
        return state
    
    def search_hotels(self, state: TravelState) -> TravelState:
        """Search for hotels using Booking.com API"""
        try:
            request = state["request"]
            
            # Method 1: Official Booking.com for Business API
            hotels = self._search_booking_com_official(request)
            
            # Method 2: Alternative - RapidAPI Booking.com endpoint (fallback)
            if not hotels:
                hotels = self._search_booking_com_rapidapi(request)
            
            # Method 3: Fallback to mock data if APIs fail
            if not hotels:
                hotels = self._get_mock_hotels()
                print("⚠️  Using mock data - API requests failed")
            
            state["raw_hotels"] = hotels
            state["messages"].append(
                AIMessage(content=f"Found {len(hotels)} hotel options from Booking.com")
            )
            
        except Exception as e:
            state["error"] = f"Hotel search failed: {str(e)}"
            # Fallback to mock data on error
            state["raw_hotels"] = self._get_mock_hotels()
        
        return state
    
    def _search_booking_com_official(self, request: TravelRequest) -> List[HotelOption]:
        """Search using official Booking.com for Business API"""
        try:
            # Booking.com for Business API endpoint
            base_url = "https://distribution-xml.booking.com/json/bookings.getHotels"
            
            # API credentials from environment
            api_key = os.getenv("BOOKING_COM_API_KEY")
            secret = os.getenv("BOOKING_COM_SECRET")
            
            if not api_key or not secret:
                print("⚠️  Booking.com API credentials not found in .env")
                return []
            
            # Convert city name to destination ID (you'd need a lookup service)
            dest_id = self._get_destination_id(request.destination_city)
            
            # API parameters
            params = {
                "hotel_ids": "",  # Leave empty to search by destination
                "destination_id": dest_id,
                "checkin": request.departure_date,
                "checkout": request.return_date,
                "adults": request.passengers,
                "children": 0,
                "language": "en-us",
                "currency": "USD",
                "extras": "hotel_details,room_details,room_photos"
            }
            
            headers = {
                "User-Agent": "TravelBookingBot/1.0",
                "Content-Type": "application/json"
            }
            
            # Add authentication (varies by Booking.com API type)
            # For XML API, you'd use different auth method
            auth_params = {
                "username": api_key,
                "password": secret
            }
            params.update(auth_params)
            
            print(f"🔍 Searching Booking.com for hotels in {request.destination_city}...")
            response = requests.get(base_url, params=params, headers=headers, timeout=30)
            
            if response.status_code == 200:
                data = response.json()
                return self._parse_booking_com_response(data)
            else:
                print(f"❌ Booking.com API error: {response.status_code}")
                return []
                
        except Exception as e:
            print(f"❌ Official Booking.com API error: {str(e)}")
            return []
    
    def _search_booking_com_rapidapi(self, request: TravelRequest) -> List[HotelOption]:
        """Search using RapidAPI Booking.com endpoint (alternative)"""
        try:
            # RapidAPI Booking.com endpoint
            url = "https://booking-com.p.rapidapi.com/v1/hotels/search"
            
            rapidapi_key = os.getenv("RAPIDAPI_KEY")
            if not rapidapi_key:
                print("⚠️  RapidAPI key not found in .env")
                return []
            
            # Get destination ID from city name
            dest_id = self._get_destination_id_rapidapi(request.destination_city)
            
            headers = {
                "X-RapidAPI-Key": rapidapi_key,
                "X-RapidAPI-Host": "booking-com.p.rapidapi.com",
                "Content-Type": "application/json"
            }
            
            params = {
                "dest_id": dest_id,
                "order_by": "popularity",
                "filter_by_currency": "USD",
                "adults_number": request.passengers,
                "checkin_date": request.departure_date,
                "checkout_date": request.return_date,
                "locale": "en-gb",
                "units": "metric",
                "room_number": 1,
                "children_number": 0
            }
            
            print(f"🔍 Searching via RapidAPI for hotels in {request.destination_city}...")
            response = requests.get(url, headers=headers, params=params, timeout=30)
            
            if response.status_code == 200:
                data = response.json()
                return self._parse_rapidapi_response(data)
            else:
                print(f"❌ RapidAPI Booking.com error: {response.status_code}")
                return []
                
        except Exception as e:
            print(f"❌ RapidAPI Booking.com error: {str(e)}")
            return []
    
    def _get_destination_id(self, city_name: str) -> str:
        """Get Booking.com destination ID for a city (simplified lookup)"""
        # In production, you'd use Booking.com's location API
        city_mapping = {
            "london": "-2601889",
            "paris": "-1456928", 
            "new york": "-2090174",
            "tokyo": "-246227",
            "barcelona": "-372490",
            "amsterdam": "-2140479",
            "rome": "-126693",
            "berlin": "-1746443"
        }
        return city_mapping.get(city_name.lower(), "-2601889")  # Default to London
    
    def _get_destination_id_rapidapi(self, city_name: str) -> str:
        """Get destination ID for RapidAPI endpoint"""
        try:
            # First, get the destination ID using the locations endpoint
            url = "https://booking-com.p.rapidapi.com/v1/hotels/locations"
            
            headers = {
                "X-RapidAPI-Key": os.getenv("RAPIDAPI_KEY"),
                "X-RapidAPI-Host": "booking-com.p.rapidapi.com"
            }
            
            params = {
                "locale": "en-gb",
                "name": city_name
            }
            
            response = requests.get(url, headers=headers, params=params, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                if data and len(data) > 0:
                    return str(data[0]["dest_id"])
            
            # Fallback to hardcoded mapping
            return self._get_destination_id(city_name)
            
        except Exception as e:
            print(f"⚠️  Destination ID lookup failed: {str(e)}")
            return self._get_destination_id(city_name)
    
    def _parse_booking_com_response(self, data: dict) -> List[HotelOption]:
        """Parse official Booking.com API response"""
        hotels = []
        try:
            # The structure depends on the specific Booking.com API endpoint
            hotel_list = data.get("result", [])
            
            for hotel_data in hotel_list[:10]:  # Limit to 10 results
                # Extract hotel information
                hotel = HotelOption(
                    hotel_id=str(hotel_data.get("hotel_id", "")),
                    name=hotel_data.get("hotel_name", "Unknown Hotel"),
                    rating=float(hotel_data.get("class", 0)),
                    price_per_night=float(hotel_data.get("min_total_price", 0)),
                    amenities=hotel_data.get("facilities", [])[:5],  # First 5 amenities
                    location=hotel_data.get("address", "Unknown Location")
                )
                hotels.append(hotel)
                
        except Exception as e:
            print(f"❌ Error parsing Booking.com response: {str(e)}")
        
        return hotels
    
    def _parse_rapidapi_response(self, data: dict) -> List[HotelOption]:
        """Parse RapidAPI Booking.com response"""
        hotels = []
        try:
            hotel_list = data.get("result", [])
            
            for hotel_data in hotel_list[:10]:  # Limit to 10 results
                # Parse price (could be in different formats)
                price_info = hotel_data.get("price_breakdown", {})
                price_per_night = 0
                
                if "gross_price" in price_info:
                    price_per_night = float(price_info["gross_price"])
                elif "all_inclusive_price" in price_info:
                    price_per_night = float(price_info["all_inclusive_price"])
                
                # Parse amenities
                amenities = []
                facilities = hotel_data.get("hotel_facilities", [])
                for facility in facilities[:5]:
                    if isinstance(facility, dict):
                        amenities.append(facility.get("name", ""))
                    else:
                        amenities.append(str(facility))
                
                hotel = HotelOption(
                    hotel_id=str(hotel_data.get("hotel_id", "")),
                    name=hotel_data.get("hotel_name", "Unknown Hotel"),
                    rating=float(hotel_data.get("review_score", 0) / 2),  # Convert to 5-star scale
                    price_per_night=price_per_night,
                    amenities=amenities,
                    location=hotel_data.get("address", "Unknown Location")
                )
                hotels.append(hotel)
                
        except Exception as e:
            print(f"❌ Error parsing RapidAPI response: {str(e)}")
        
        return hotels
    
    def _get_mock_hotels(self) -> List[HotelOption]:
        """Fallback mock hotel data"""
        return [
            HotelOption(
                hotel_id="HTL001",
                name="London Grand Hotel",
                rating=4.5,
                price_per_night=180.00,
                amenities=["WiFi", "Gym", "Restaurant", "Room Service"],
                location="Central London"
            ),
            HotelOption(
                hotel_id="HTL002",
                name="Budget Stay Inn",
                rating=3.2,
                price_per_night=85.00,
                amenities=["WiFi", "24hr Reception"],
                location="East London"
            ),
            HotelOption(
                hotel_id="HTL003",
                name="Luxury Palace",
                rating=4.8,
                price_per_night=350.00,
                amenities=["WiFi", "Spa", "Concierge", "Pool", "Restaurant"],
                location="Mayfair"
            ),
            HotelOption(
                hotel_id="HTL004",
                name="Comfort Suites",
                rating=4.0,
                price_per_night=150.00,
                amenities=["WiFi", "Gym", "Business Center"],
                location="City Center"
            )
        ]
    
    def apply_compliance_filter(self, state: TravelState) -> TravelState:
        """Apply compliance rules to filter options"""
        try:
            rules = state["compliance_rules"]
            
            # Filter flights
            filtered_flights = [
                flight for flight in state["raw_flights"]
                if (flight.price <= rules.max_budget_flight and 
                    (rules.preferred_class == "any" or flight.class_type == rules.preferred_class))
            ]
            
            # Filter hotels
            filtered_hotels = [
                hotel for hotel in state["raw_hotels"]
                if (hotel.price_per_night <= rules.max_budget_hotel and 
                    hotel.rating >= rules.min_hotel_rating)
            ]
            
            state["filtered_flights"] = filtered_flights
            state["filtered_hotels"] = filtered_hotels
            
            state["messages"].append(
                AIMessage(content=f"After compliance filtering: {len(filtered_flights)} flights, {len(filtered_hotels)} hotels")
            )
            
        except Exception as e:
            state["error"] = f"Compliance filtering failed: {str(e)}"
        
        return state
    
    def rank_options(self, state: TravelState) -> TravelState:
        """Rank and select top 3 options for each category"""
        try:
            # Rank flights by price and duration
            flights = sorted(state["filtered_flights"], 
                           key=lambda x: (x.price, x.duration_minutes))[:3]
            
            # Rank hotels by rating and price
            hotels = sorted(state["filtered_hotels"], 
                          key=lambda x: (-x.rating, x.price_per_night))[:3]
            
            state["top_options"] = {
                "flights": flights,
                "hotels": hotels
            }
            
            state["messages"].append(
                AIMessage(content="Ranked top 3 options for flights and hotels")
            )
            
        except Exception as e:
            state["error"] = f"Ranking failed: {str(e)}"
        
        return state
    
    def get_human_approval(self, state: TravelState) -> TravelState:
        """Present options to human for approval"""
        try:
            top_options = state["top_options"]
            
            print("\n" + "="*60)
            print("TOP FLIGHT OPTIONS:")
            print("="*60)
            for i, flight in enumerate(top_options["flights"], 1):
                print(f"{i}. {flight.airline} ({flight.flight_id})")
                print(f"   Time: {flight.departure_time} - {flight.arrival_time}")
                print(f"   Price: ${flight.price:.2f} | Class: {flight.class_type}")
                print(f"   Duration: {flight.duration_minutes // 60}h {flight.duration_minutes % 60}m")
                print()
            
            print("="*60)
            print("TOP HOTEL OPTIONS:")
            print("="*60)
            for i, hotel in enumerate(top_options["hotels"], 1):
                print(f"{i}. {hotel.name}")
                print(f"   Rating: {hotel.rating}⭐ | Location: {hotel.location}")
                print(f"   Price: ${hotel.price_per_night:.2f}/night")
                print(f"   Amenities: {', '.join(hotel.amenities[:3])}...")
                print()
            
            # Get user selection (in real scenario, this would be interactive)
            flight_choice = int(input("Select flight option (1-3): ")) - 1
            hotel_choice = int(input("Select hotel option (1-3): ")) - 1
            
            state["user_selection"] = {
                "flight": top_options["flights"][flight_choice],
                "hotel": top_options["hotels"][hotel_choice]
            }
            
            state["messages"].append(
                HumanMessage(content=f"Selected flight {flight_choice+1} and hotel {hotel_choice+1}")
            )
            
        except Exception as e:
            # For demo purposes, auto-select first options if input fails
            state["user_selection"] = {
                "flight": state["top_options"]["flights"][0],
                "hotel": state["top_options"]["hotels"][0]
            }
            state["messages"].append(
                AIMessage(content="Auto-selected first options due to input error")
            )
        
        return state
    
    def book_selected_options(self, state: TravelState) -> TravelState:
        """Book the selected travel options (simulated)"""
        try:
            selection = state["user_selection"]
            request = state["request"]
            
            # Simulate booking process
            print("\n" + "="*50)
            print("BOOKING IN PROGRESS...")
            print("="*50)
            
            import time
            time.sleep(2)  # Simulate processing time
            
            # Generate booking confirmation
            booking_ref_flight = f"FLT{datetime.now().strftime('%Y%m%d%H%M')}"
            booking_ref_hotel = f"HTL{datetime.now().strftime('%Y%m%d%H%M')}"
            
            confirmation = {
                "flight_booking": {
                    "reference": booking_ref_flight,
                    "flight": selection["flight"],
                    "status": "CONFIRMED",
                    "total_price": selection["flight"].price * request.passengers
                },
                "hotel_booking": {
                    "reference": booking_ref_hotel,
                    "hotel": selection["hotel"],
                    "status": "CONFIRMED",
                    "check_in": request.departure_date,
                    "check_out": request.return_date,
                    "nights": 7,  # Calculate based on dates
                    "total_price": selection["hotel"].price_per_night * 7
                }
            }
            
            state["booking_confirmation"] = confirmation
            state["messages"].append(
                AIMessage(content="Booking completed successfully")
            )
            
        except Exception as e:
            state["error"] = f"Booking failed: {str(e)}"
        
        return state
    
    def send_confirmation(self, state: TravelState) -> TravelState:
        """Send booking confirmation"""
        try:
            confirmation = state["booking_confirmation"]
            
            print("\n" + "="*60)
            print("🎉 BOOKING CONFIRMATION")
            print("="*60)
            
            # Flight confirmation
            flight_booking = confirmation["flight_booking"]
            print(f"✈️  FLIGHT BOOKING CONFIRMED")
            print(f"Reference: {flight_booking['reference']}")
            print(f"Flight: {flight_booking['flight'].airline} {flight_booking['flight'].flight_id}")
            print(f"Route: {state['request'].departure_city} → {state['request'].destination_city}")
            print(f"Departure: {flight_booking['flight'].departure_time}")
            print(f"Total Price: ${flight_booking['total_price']:.2f}")
            print()
            
            # Hotel confirmation
            hotel_booking = confirmation["hotel_booking"]
            print(f"🏨 HOTEL BOOKING CONFIRMED")
            print(f"Reference: {hotel_booking['reference']}")
            print(f"Hotel: {hotel_booking['hotel'].name}")
            print(f"Location: {hotel_booking['hotel'].location}")
            print(f"Check-in: {hotel_booking['check_in']}")
            print(f"Check-out: {hotel_booking['check_out']}")
            print(f"Nights: {hotel_booking['nights']}")
            print(f"Total Price: ${hotel_booking['total_price']:.2f}")
            print()
            
            total_cost = flight_booking['total_price'] + hotel_booking['total_price']
            print(f"💰 TOTAL TRIP COST: ${total_cost:.2f}")
            print("="*60)
            
            # Simulate sending email/SMS notification
            print("\n📧 Confirmation email sent to user")
            print("📱 SMS notification sent")
            
            state["messages"].append(
                AIMessage(content=f"Confirmation sent. Total trip cost: ${total_cost:.2f}")
            )
            
        except Exception as e:
            state["error"] = f"Confirmation sending failed: {str(e)}"
        
        return state
    
    def run_workflow(self, travel_request: Optional[str] = None):
        """Execute the complete travel booking workflow"""
        initial_state = TravelState(
            request=None,
            compliance_rules=None,
            raw_flights=[],
            raw_hotels=[],
            filtered_flights=[],
            filtered_hotels=[],
            top_options={},
            user_selection=None,
            booking_confirmation=None,
            messages=[HumanMessage(content=travel_request or "Book travel from NYC to London")],
            error=None
        )
        
        try:
            # Run the workflow
            final_state = self.workflow.invoke(initial_state)
            
            if final_state.get("error"):
                print(f"❌ Workflow failed: {final_state['error']}")
                return None
            
            return final_state["booking_confirmation"]
            
        except Exception as e:
            print(f"❌ Workflow execution failed: {str(e)}")
            return None

# Usage Example
def main():
    """Run the travel booking workflow"""
    print("🚀 Starting Travel Booking Workflow")
    print("="*50)
    
    # Initialize workflow
    booking_system = TravelBookingWorkflow()
    
    # Run the workflow
    result = booking_system.run_workflow(
        "I need to book a trip from New York to London from June 15-22, 2024"
    )
    
    if result:
        print("\n✅ Travel booking workflow completed successfully!")
    else:
        print("\n❌ Travel booking workflow failed!")

# Run the workflow
if __name__ == "__main__":
    main()

# Additional helper functions for Jupyter Notebook usage
def create_custom_workflow(max_flight_budget=1000, max_hotel_budget=200, preferred_class="economy"):
    """Create a workflow with custom compliance rules"""
    workflow = TravelBookingWorkflow()
    workflow.compliance_rules = ComplianceRules(
        max_budget_flight=max_flight_budget,
        max_budget_hotel=max_hotel_budget,
        preferred_class=preferred_class
    )
    return workflow

def quick_search(departure_city, destination_city, departure_date, return_date, passengers=1):
    """Quick travel search function"""
    workflow = TravelBookingWorkflow()
    # You could modify the parse_travel_request method to use these parameters
    return workflow.run_workflow(f"Book travel from {departure_city} to {destination_city}")

# Example of running with custom parameters
# workflow = create_custom_workflow(max_flight_budget=1500, preferred_class="business")
# result = workflow.run_workflow("NYC to Tokyo business class trip")
