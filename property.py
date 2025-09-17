import asyncio
import json
import requests
from typing import Dict, List, Optional, TypedDict
from dataclasses import dataclass
from datetime import datetime
import pandas as pd
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
import time
import re

# LangGraph imports
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolExecutor, ToolInvocation
from langchain_core.messages import HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool

# State definition for LangGraph
class PropertyState(TypedDict):
    location: str
    search_radius: float
    property_type: str
    budget_range: tuple
    properties_data: List[Dict]
    market_analysis: Dict
    recommendations: List[Dict]
    current_step: str
    error_message: Optional[str]

@dataclass
class PropertyData:
    address: str
    price: Optional[float]
    property_type: str
    bedrooms: Optional[int]
    bathrooms: Optional[int]
    area: Optional[float]
    google_rating: Optional[float]
    review_count: int
    reviews: List[str]
    coordinates: tuple
    nearby_amenities: List[str]
    market_trends: Dict
    estimated_value: Optional[float]

class GoogleMapsScraper:
    def __init__(self):
        self.setup_driver()
    
    def setup_driver(self):
        """Setup Chrome driver with appropriate options"""
        chrome_options = Options()
        chrome_options.add_argument("--headless")
        chrome_options.add_argument("--no-sandbox")
        chrome_options.add_argument("--disable-dev-shm-usage")
        chrome_options.add_argument("--disable-gpu")
        chrome_options.add_argument("--window-size=1920,1080")
        chrome_options.add_experimental_option("excludeSwitches", ["enable-automation"])
        chrome_options.add_experimental_option('useAutomationExtension', False)
        
        try:
            self.driver = webdriver.Chrome(options=chrome_options)
            self.driver.execute_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")
        except Exception as e:
            print(f"Error setting up Chrome driver: {e}")
            self.driver = None
    
    def search_properties_on_maps(self, location: str, property_type: str) -> List[Dict]:
        """Search for properties on Google Maps"""
        if not self.driver:
            return []
        
        properties = []
        try:
            search_query = f"{property_type} for sale in {location}"
            maps_url = f"https://www.google.com/maps/search/{search_query.replace(' ', '+')}"
            
            self.driver.get(maps_url)
            time.sleep(3)
            
            # Wait for results to load
            WebDriverWait(self.driver, 10).until(
                EC.presence_of_element_located((By.CSS_SELECTOR, "[data-result-index]"))
            )
            
            # Get property listings
            property_elements = self.driver.find_elements(By.CSS_SELECTOR, "[data-result-index]")
            
            for element in property_elements[:20]:  # Limit to first 20 results
                try:
                    property_data = self.extract_property_info(element)
                    if property_data:
                        properties.append(property_data)
                except Exception as e:
                    print(f"Error extracting property info: {e}")
                    continue
                    
        except Exception as e:
            print(f"Error searching properties: {e}")
        
        return properties
    
    def extract_property_info(self, element) -> Optional[Dict]:
        """Extract property information from a Google Maps element"""
        try:
            # Click on the property to get more details
            element.click()
            time.sleep(2)
            
            # Extract basic info
            name_element = self.driver.find_element(By.CSS_SELECTOR, "h1[data-attrid='title']")
            name = name_element.text if name_element else "Unknown"
            
            # Extract rating and reviews
            rating_element = self.driver.find_elements(By.CSS_SELECTOR, "[data-value='Rating']")
            rating = float(rating_element[0].text) if rating_element else None
            
            review_elements = self.driver.find_elements(By.CSS_SELECTOR, "[data-review-id]")
            reviews = [elem.text for elem in review_elements[:5]]  # Get first 5 reviews
            
            # Extract address
            address_element = self.driver.find_elements(By.CSS_SELECTOR, "[data-item-id='address']")
            address = address_element[0].text if address_element else "Unknown"
            
            return {
                'name': name,
                'address': address,
                'rating': rating,
                'review_count': len(review_elements),
                'reviews': reviews,
                'extraction_time': datetime.now().isoformat()
            }
            
        except Exception as e:
            print(f"Error extracting property details: {e}")
            return None
    
    def get_nearby_amenities(self, coordinates: tuple, radius: int = 1000) -> List[str]:
        """Get nearby amenities using Google Places API"""
        # This would require Google Places API key
        # For demo purposes, returning sample amenities
        sample_amenities = [
            "Metro Station - 500m",
            "Shopping Mall - 800m",
            "Hospital - 1.2km",
            "School - 300m",
            "Park - 600m"
        ]
        return sample_amenities
    
    def close(self):
        """Close the driver"""
        if self.driver:
            self.driver.quit()

class PropertyAnalyzer:
    def __init__(self, openai_api_key: str):
        self.llm = ChatOpenAI(api_key=openai_api_key, model="gpt-4")
    
    def analyze_market_trends(self, properties_data: List[Dict], location: str) -> Dict:
        """Analyze market trends from property data"""
        if not properties_data:
            return {"error": "No property data available for analysis"}
        
        # Calculate basic statistics
        prices = [p.get('price', 0) for p in properties_data if p.get('price')]
        ratings = [p.get('rating', 0) for p in properties_data if p.get('rating')]
        
        analysis = {
            'total_properties': len(properties_data),
            'average_price': sum(prices) / len(prices) if prices else 0,
            'price_range': {
                'min': min(prices) if prices else 0,
                'max': max(prices) if prices else 0
            },
            'average_rating': sum(ratings) / len(ratings) if ratings else 0,
            'location': location,
            'analysis_date': datetime.now().isoformat()
        }
        
        return analysis
    
    def generate_recommendations(self, state: PropertyState) -> List[Dict]:
        """Generate property recommendations using AI"""
        properties_data = state.get('properties_data', [])
        budget_range = state.get('budget_range', (0, 0))
        
        recommendations = []
        
        for prop in properties_data:
            score = self.calculate_property_score(prop, budget_range)
            if score > 0.6:  # Threshold for recommendation
                recommendations.append({
                    'property': prop,
                    'score': score,
                    'reasons': self.get_recommendation_reasons(prop, budget_range)
                })
        
        # Sort by score descending
        recommendations.sort(key=lambda x: x['score'], reverse=True)
        
        return recommendations[:10]  # Top 10 recommendations
    
    def calculate_property_score(self, property_data: Dict, budget_range: tuple) -> float:
        """Calculate a score for a property based on various factors"""
        score = 0.0
        
        # Rating factor (0-1)
        if property_data.get('rating'):
            score += property_data['rating'] / 5.0 * 0.3
        
        # Review count factor (normalized)
        review_count = property_data.get('review_count', 0)
        if review_count > 0:
            score += min(review_count / 100, 1.0) * 0.2
        
        # Budget compatibility (0-1)
        price = property_data.get('price', 0)
        if price and budget_range[0] <= price <= budget_range[1]:
            score += 0.3
        
        # Location desirability (based on amenities)
        amenities_count = len(property_data.get('nearby_amenities', []))
        score += min(amenities_count / 10, 1.0) * 0.2
        
        return score
    
    def get_recommendation_reasons(self, property_data: Dict, budget_range: tuple) -> List[str]:
        """Get reasons why a property is recommended"""
        reasons = []
        
        if property_data.get('rating', 0) >= 4.0:
            reasons.append(f"High rating: {property_data['rating']}/5.0")
        
        if property_data.get('review_count', 0) >= 50:
            reasons.append(f"Well-reviewed: {property_data['review_count']} reviews")
        
        price = property_data.get('price', 0)
        if price and budget_range[0] <= price <= budget_range[1]:
            reasons.append("Within budget range")
        
        amenities_count = len(property_data.get('nearby_amenities', []))
        if amenities_count >= 5:
            reasons.append(f"Good amenities: {amenities_count} nearby")
        
        return reasons

# LangGraph Tools
@tool
def search_properties_tool(location: str, property_type: str) -> List[Dict]:
    """Search for properties using Google Maps scraper"""
    scraper = GoogleMapsScraper()
    try:
        properties = scraper.search_properties_on_maps(location, property_type)
        return properties
    finally:
        scraper.close()

@tool
def analyze_market_tool(properties_data: List[Dict], location: str) -> Dict:
    """Analyze market trends from property data"""
    analyzer = PropertyAnalyzer(openai_api_key="your-openai-api-key")
    return analyzer.analyze_market_trends(properties_data, location)

# LangGraph Node Functions
def search_properties_node(state: PropertyState) -> PropertyState:
    """Node to search for properties"""
    location = state['location']
    property_type = state['property_type']
    
    try:
        properties = search_properties_tool.invoke({
            'location': location,
            'property_type': property_type
        })
        
        state['properties_data'] = properties
        state['current_step'] = 'properties_found'
        
    except Exception as e:
        state['error_message'] = f"Error searching properties: {str(e)}"
        state['current_step'] = 'error'
    
    return state

def analyze_market_node(state: PropertyState) -> PropertyState:
    """Node to analyze market trends"""
    try:
        analysis = analyze_market_tool.invoke({
            'properties_data': state['properties_data'],
            'location': state['location']
        })
        
        state['market_analysis'] = analysis
        state['current_step'] = 'market_analyzed'
        
    except Exception as e:
        state['error_message'] = f"Error analyzing market: {str(e)}"
        state['current_step'] = 'error'
    
    return state

def generate_recommendations_node(state: PropertyState) -> PropertyState:
    """Node to generate property recommendations"""
    try:
        analyzer = PropertyAnalyzer(openai_api_key="your-openai-api-key")
        recommendations = analyzer.generate_recommendations(state)
        
        state['recommendations'] = recommendations
        state['current_step'] = 'completed'
        
    except Exception as e:
        state['error_message'] = f"Error generating recommendations: {str(e)}"
        state['current_step'] = 'error'
    
    return state

def should_continue(state: PropertyState) -> str:
    """Determine the next step in the workflow"""
    current_step = state.get('current_step', '')
    
    if current_step == 'error':
        return END
    elif current_step == 'properties_found':
        return 'analyze_market'
    elif current_step == 'market_analyzed':
        return 'generate_recommendations'
    elif current_step == 'completed':
        return END
    else:
        return 'search_properties'

# Main PropertyIntelligenceSystem class
class PropertyIntelligenceSystem:
    def __init__(self, openai_api_key: str):
        self.openai_api_key = openai_api_key
        self.setup_workflow()
    
    def setup_workflow(self):
        """Setup the LangGraph workflow"""
        workflow = StateGraph(PropertyState)
        
        # Add nodes
        workflow.add_node("search_properties", search_properties_node)
        workflow.add_node("analyze_market", analyze_market_node)
        workflow.add_node("generate_recommendations", generate_recommendations_node)
        
        # Add edges
        workflow.set_entry_point("search_properties")
        workflow.add_conditional_edges(
            "search_properties",
            should_continue,
            {
                "analyze_market": "analyze_market",
                END: END
            }
        )
        workflow.add_conditional_edges(
            "analyze_market",
            should_continue,
            {
                "generate_recommendations": "generate_recommendations",
                END: END
            }
        )
        workflow.add_conditional_edges(
            "generate_recommendations",
            should_continue,
            {
                END: END
            }
        )
        
        self.app = workflow.compile()
    
    async def run_analysis(self, location: str, property_type: str = "house", 
                          budget_range: tuple = (0, 1000000)) -> Dict:
        """Run the complete property analysis workflow"""
        
        initial_state: PropertyState = {
            'location': location,
            'search_radius': 5.0,
            'property_type': property_type,
            'budget_range': budget_range,
            'properties_data': [],
            'market_analysis': {},
            'recommendations': [],
            'current_step': 'start',
            'error_message': None
        }
        
        # Run the workflow
        final_state = await self.app.ainvoke(initial_state)
        
        return {
            'properties_found': len(final_state.get('properties_data', [])),
            'market_analysis': final_state.get('market_analysis', {}),
            'recommendations': final_state.get('recommendations', []),
            'status': final_state.get('current_step', 'unknown'),
            'error': final_state.get('error_message')
        }
    
    def export_results(self, results: Dict, filename: str = 'property_analysis.json'):
        """Export analysis results to JSON file"""
        with open(filename, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"Results exported to {filename}")

# Usage example
async def main():
    # Initialize the system
    system = PropertyIntelligenceSystem(openai_api_key="your-openai-api-key-here")
    
    # Run analysis for a specific location
    results = await system.run_analysis(
        location="Mumbai, Maharashtra",
        property_type="apartment",
        budget_range=(5000000, 15000000)  # 50L to 1.5Cr INR
    )
    
    # Print results
    print("Property Analysis Results:")
    print(f"Properties found: {results['properties_found']}")
    print(f"Status: {results['status']}")
    
    if results['recommendations']:
        print("\nTop Recommendations:")
        for i, rec in enumerate(results['recommendations'][:5]):
            print(f"{i+1}. Score: {rec['score']:.2f}")
            print(f"   Reasons: {', '.join(rec['reasons'])}")
    
    # Export results
    system.export_results(results)

# Run the system
if __name__ == "__main__":
    # Note: You'll need to install required packages:
    # pip install langgraph langchain-openai selenium pandas requests
    
    # Also need to set up ChromeDriver for Selenium
    # Download from: https://chromedriver.chromium.org/
    
    asyncio.run(main())