import asyncio
import json
import re
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from urllib.parse import quote, urljoin
import aiohttp
from bs4 import BeautifulSoup
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver
from typing_extensions import TypedDict
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class Product:
    """Product data structure"""
    name: str
    price: float
    rating: float
    reviews_count: int
    url: str
    platform: str
    image_url: str = ""
    description: str = ""
    availability: str = "In Stock"

class ShoppingState(TypedDict):
    """State structure for the shopping agent"""
    query: str
    products: List[Product]
    amazon_products: List[Product]
    flipkart_products: List[Product]
    comparison_result: Dict[str, Any]
    recommendation: str
    error: Optional[str]

class BaseShoppingScraper:
    """Base class for shopping platform scrapers"""
    
    def __init__(self):
        self.session = None
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
    
    async def create_session(self):
        """Create aiohttp session"""
        if not self.session:
            self.session = aiohttp.ClientSession(headers=self.headers)
    
    async def close_session(self):
        """Close aiohttp session"""
        if self.session:
            await self.session.close()
    
    async def fetch_page(self, url: str) -> Optional[str]:
        """Fetch webpage content"""
        try:
            await self.create_session()
            async with self.session.get(url, timeout=10) as response:
                if response.status == 200:
                    return await response.text()
                else:
                    logger.warning(f"Failed to fetch {url}: {response.status}")
                    return None
        except Exception as e:
            logger.error(f"Error fetching {url}: {str(e)}")
            return None
    
    def extract_price(self, price_text: str) -> float:
        """Extract numerical price from text"""
        if not price_text:
            return 0.0
        
        # Remove currency symbols and extract numbers
        price_match = re.search(r'[\d,]+\.?\d*', price_text.replace(',', ''))
        if price_match:
            return float(price_match.group().replace(',', ''))
        return 0.0
    
    def extract_rating(self, rating_text: str) -> float:
        """Extract numerical rating from text"""
        if not rating_text:
            return 0.0
        
        rating_match = re.search(r'(\d+\.?\d*)', rating_text)
        if rating_match:
            return float(rating_match.group(1))
        return 0.0

class AmazonScraper(BaseShoppingScraper):
    """Amazon product scraper"""
    
    def __init__(self):
        super().__init__()
        self.base_url = "https://www.amazon.in"
        self.search_url = "https://www.amazon.in/s?k={}"
    
    async def search_products(self, query: str, limit: int = 10) -> List[Product]:
        """Search for products on Amazon"""
        products = []
        try:
            search_url = self.search_url.format(quote(query))
            html_content = await self.fetch_page(search_url)
            
            if not html_content:
                return products
            
            soup = BeautifulSoup(html_content, 'html.parser')
            product_containers = soup.find_all('div', {'data-component-type': 's-search-result'})
            
            for container in product_containers[:limit]:
                try:
                    product = self._extract_product_info(container)
                    if product:
                        products.append(product)
                except Exception as e:
                    logger.warning(f"Error extracting Amazon product: {str(e)}")
                    continue
            
        except Exception as e:
            logger.error(f"Error searching Amazon: {str(e)}")
        
        return products
    
    def _extract_product_info(self, container) -> Optional[Product]:
        """Extract product information from container"""
        try:
            # Product name
            name_elem = container.find('h2', class_='a-size-mini')
            if not name_elem:
                name_elem = container.find('span', class_='a-size-base-plus')
            name = name_elem.get_text(strip=True) if name_elem else "Unknown Product"
            
            # Price
            price_elem = container.find('span', class_='a-price-whole')
            if not price_elem:
                price_elem = container.find('span', class_='a-offscreen')
            price_text = price_elem.get_text(strip=True) if price_elem else "0"
            price = self.extract_price(price_text)
            
            # Rating
            rating_elem = container.find('span', class_='a-icon-alt')
            rating_text = rating_elem.get_text(strip=True) if rating_elem else "0"
            rating = self.extract_rating(rating_text)
            
            # Reviews count
            reviews_elem = container.find('span', class_='a-size-base')
            reviews_text = reviews_elem.get_text(strip=True) if reviews_elem else "0"
            reviews_count = int(re.sub(r'[^\d]', '', reviews_text)) if reviews_text else 0
            
            # Product URL
            link_elem = container.find('h2').find('a') if container.find('h2') else None
            product_url = urljoin(self.base_url, link_elem['href']) if link_elem else ""
            
            # Image URL
            img_elem = container.find('img', class_='s-image')
            image_url = img_elem.get('src', '') if img_elem else ""
            
            return Product(
                name=name,
                price=price,
                rating=rating,
                reviews_count=reviews_count,
                url=product_url,
                platform="Amazon",
                image_url=image_url
            )
            
        except Exception as e:
            logger.warning(f"Error extracting Amazon product info: {str(e)}")
            return None

class FlipkartScraper(BaseShoppingScraper):
    """Flipkart product scraper"""
    
    def __init__(self):
        super().__init__()
        self.base_url = "https://www.flipkart.com"
        self.search_url = "https://www.flipkart.com/search?q={}"
    
    async def search_products(self, query: str, limit: int = 10) -> List[Product]:
        """Search for products on Flipkart"""
        products = []
        try:
            search_url = self.search_url.format(quote(query))
            html_content = await self.fetch_page(search_url)
            
            if not html_content:
                return products
            
            soup = BeautifulSoup(html_content, 'html.parser')
            product_containers = soup.find_all('div', class_='_1AtVbE')
            
            for container in product_containers[:limit]:
                try:
                    product = self._extract_product_info(container)
                    if product:
                        products.append(product)
                except Exception as e:
                    logger.warning(f"Error extracting Flipkart product: {str(e)}")
                    continue
            
        except Exception as e:
            logger.error(f"Error searching Flipkart: {str(e)}")
        
        return products
    
    def _extract_product_info(self, container) -> Optional[Product]:
        """Extract product information from container"""
        try:
            # Product name
            name_elem = container.find('div', class_='_4rR01T')
            name = name_elem.get_text(strip=True) if name_elem else "Unknown Product"
            
            # Price
            price_elem = container.find('div', class_='_30jeq3')
            price_text = price_elem.get_text(strip=True) if price_elem else "0"
            price = self.extract_price(price_text)
            
            # Rating
            rating_elem = container.find('div', class_='_3LWZlK')
            rating_text = rating_elem.get_text(strip=True) if rating_elem else "0"
            rating = self.extract_rating(rating_text)
            
            # Reviews count
            reviews_elem = container.find('span', class_='_2_R_DZ')
            reviews_text = reviews_elem.get_text(strip=True) if reviews_elem else "0"
            reviews_count = int(re.sub(r'[^\d]', '', reviews_text)) if reviews_text else 0
            
            # Product URL
            link_elem = container.find('a', class_='_1fQZEK')
            product_url = urljoin(self.base_url, link_elem['href']) if link_elem else ""
            
            # Image URL
            img_elem = container.find('img', class_='_396cs4')
            image_url = img_elem.get('src', '') if img_elem else ""
            
            return Product(
                name=name,
                price=price,
                rating=rating,
                reviews_count=reviews_count,
                url=product_url,
                platform="Flipkart",
                image_url=image_url
            )
            
        except Exception as e:
            logger.warning(f"Error extracting Flipkart product info: {str(e)}")
            return None

class ShoppingAgent:
    """Main shopping agent using LangGraph"""
    
    def __init__(self):
        self.amazon_scraper = AmazonScraper()
        self.flipkart_scraper = FlipkartScraper()
        self.graph = self._build_graph()
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow"""
        workflow = StateGraph(ShoppingState)
        
        # Add nodes
        workflow.add_node("search_amazon", self.search_amazon)
        workflow.add_node("search_flipkart", self.search_flipkart)
        workflow.add_node("combine_results", self.combine_results)
        workflow.add_node("compare_products", self.compare_products)
        workflow.add_node("generate_recommendation", self.generate_recommendation)
        
        # Add edges
        workflow.set_entry_point("search_amazon")
        workflow.add_edge("search_amazon", "search_flipkart")
        workflow.add_edge("search_flipkart", "combine_results")
        workflow.add_edge("combine_results", "compare_products")
        workflow.add_edge("compare_products", "generate_recommendation")
        workflow.add_edge("generate_recommendation", END)
        
        return workflow.compile()
    
    async def search_amazon(self, state: ShoppingState) -> ShoppingState:
        """Search products on Amazon"""
        logger.info(f"Searching Amazon for: {state['query']}")
        try:
            products = await self.amazon_scraper.search_products(state['query'])
            state['amazon_products'] = products
            logger.info(f"Found {len(products)} products on Amazon")
        except Exception as e:
            logger.error(f"Error searching Amazon: {str(e)}")
            state['error'] = f"Amazon search failed: {str(e)}"
        
        return state
    
    async def search_flipkart(self, state: ShoppingState) -> ShoppingState:
        """Search products on Flipkart"""
        logger.info(f"Searching Flipkart for: {state['query']}")
        try:
            products = await self.flipkart_scraper.search_products(state['query'])
            state['flipkart_products'] = products
            logger.info(f"Found {len(products)} products on Flipkart")
        except Exception as e:
            logger.error(f"Error searching Flipkart: {str(e)}")
            if 'error' in state:
                state['error'] += f" | Flipkart search failed: {str(e)}"
            else:
                state['error'] = f"Flipkart search failed: {str(e)}"
        
        return state
    
    async def combine_results(self, state: ShoppingState) -> ShoppingState:
        """Combine results from both platforms"""
        logger.info("Combining results from both platforms")
        
        all_products = []
        if 'amazon_products' in state:
            all_products.extend(state['amazon_products'])
        if 'flipkart_products' in state:
            all_products.extend(state['flipkart_products'])
        
        # Sort by rating and price
        all_products.sort(key=lambda x: (-x.rating, x.price))
        state['products'] = all_products
        
        logger.info(f"Total products combined: {len(all_products)}")
        return state
    
    async def compare_products(self, state: ShoppingState) -> ShoppingState:
        """Compare products across platforms"""
        logger.info("Comparing products")
        
        products = state.get('products', [])
        if not products:
            state['comparison_result'] = {"error": "No products found"}
            return state
        
        # Find best deals
        best_price_product = min(products, key=lambda x: x.price if x.price > 0 else float('inf'))
        best_rated_product = max(products, key=lambda x: x.rating)
        most_reviewed_product = max(products, key=lambda x: x.reviews_count)
        
        # Platform comparison
        amazon_products = [p for p in products if p.platform == "Amazon"]
        flipkart_products = [p for p in products if p.platform == "Flipkart"]
        
        amazon_avg_price = sum(p.price for p in amazon_products if p.price > 0) / len(amazon_products) if amazon_products else 0
        flipkart_avg_price = sum(p.price for p in flipkart_products if p.price > 0) / len(flipkart_products) if flipkart_products else 0
        
        comparison = {
            "total_products": len(products),
            "amazon_products_count": len(amazon_products),
            "flipkart_products_count": len(flipkart_products),
            "best_price": {
                "product": best_price_product.name,
                "price": best_price_product.price,
                "platform": best_price_product.platform,
                "url": best_price_product.url
            },
            "best_rated": {
                "product": best_rated_product.name,
                "rating": best_rated_product.rating,
                "platform": best_rated_product.platform,
                "url": best_rated_product.url
            },
            "most_reviewed": {
                "product": most_reviewed_product.name,
                "reviews": most_reviewed_product.reviews_count,
                "platform": most_reviewed_product.platform,
                "url": most_reviewed_product.url
            },
            "platform_comparison": {
                "amazon_avg_price": amazon_avg_price,
                "flipkart_avg_price": flipkart_avg_price,
                "better_platform": "Amazon" if amazon_avg_price < flipkart_avg_price else "Flipkart"
            }
        }
        
        state['comparison_result'] = comparison
        return state
    
    async def generate_recommendation(self, state: ShoppingState) -> ShoppingState:
        """Generate final recommendation"""
        logger.info("Generating recommendations")
        
        comparison = state.get('comparison_result', {})
        if 'error' in comparison:
            state['recommendation'] = "No recommendations available due to search errors."
            return state
        
        products = state.get('products', [])
        if not products:
            state['recommendation'] = "No products found for the given query."
            return state
        
        # Generate recommendation based on best overall value
        top_products = products[:5]  # Top 5 products
        
        recommendation = f"""
        Shopping Recommendation for "{state['query']}":
        
        📊 SUMMARY:
        • Found {comparison['total_products']} products total
        • Amazon: {comparison['amazon_products_count']} products
        • Flipkart: {comparison['flipkart_products_count']} products
        
        🏆 TOP RECOMMENDATIONS:
        
        1. BEST VALUE: {comparison['best_price']['product']}
           Platform: {comparison['best_price']['platform']}
           Price: ₹{comparison['best_price']['price']:,.2f}
           URL: {comparison['best_price']['url']}
        
        2. HIGHEST RATED: {comparison['best_rated']['product']}
           Platform: {comparison['best_rated']['platform']}
           Rating: {comparison['best_rated']['rating']}/5
           URL: {comparison['best_rated']['url']}
        
        3. MOST REVIEWED: {comparison['most_reviewed']['product']}
           Platform: {comparison['most_reviewed']['platform']}
           Reviews: {comparison['most_reviewed']['reviews']:,}
           URL: {comparison['most_reviewed']['url']}
        
        💡 PLATFORM ANALYSIS:
        • Average Price - Amazon: ₹{comparison['platform_comparison']['amazon_avg_price']:,.2f}
        • Average Price - Flipkart: ₹{comparison['platform_comparison']['flipkart_avg_price']:,.2f}
        • Better Platform for Pricing: {comparison['platform_comparison']['better_platform']}
        
        ⭐ TOP 5 PRODUCTS:
        """
        
        for i, product in enumerate(top_products, 1):
            recommendation += f"""
        {i}. {product.name}
           Platform: {product.platform} | Price: ₹{product.price:,.2f} | Rating: {product.rating}/5
           Reviews: {product.reviews_count:,} | URL: {product.url}
        """
        
        state['recommendation'] = recommendation
        return state
    
    async def search_and_compare(self, query: str) -> Dict[str, Any]:
        """Main method to search and compare products"""
        try:
            initial_state = ShoppingState(
                query=query,
                products=[],
                amazon_products=[],
                flipkart_products=[],
                comparison_result={},
                recommendation="",
                error=None
            )
            
            # Run the graph
            final_state = await self.graph.ainvoke(initial_state)
            
            return {
                "query": final_state.get('query', ''),
                "total_products": len(final_state.get('products', [])),
                "amazon_products": len(final_state.get('amazon_products', [])),
                "flipkart_products": len(final_state.get('flipkart_products', [])),
                "comparison": final_state.get('comparison_result', {}),
                "recommendation": final_state.get('recommendation', ''),
                "products": [
                    {
                        "name": p.name,
                        "price": p.price,
                        "rating": p.rating,
                        "reviews": p.reviews_count,
                        "platform": p.platform,
                        "url": p.url,
                        "image": p.image_url
                    } for p in final_state.get('products', [])
                ],
                "error": final_state.get('error')
            }
            
        except Exception as e:
            logger.error(f"Error in search and compare: {str(e)}")
            return {"error": str(e)}
        
        finally:
            # Clean up sessions
            await self.amazon_scraper.close_session()
            await self.flipkart_scraper.close_session()

# Example usage and testing
async def main():
    """Example usage of the shopping agent"""
    agent = ShoppingAgent()
    
    # Example searches
    queries = [
        "iPhone 15",
        "Samsung Galaxy S24",
        "MacBook Air M2",
        "Sony WH-1000XM5 headphones"
    ]
    
    for query in queries:
        print(f"\n{'='*60}")
        print(f"SEARCHING FOR: {query}")
        print(f"{'='*60}")
        
        try:
            result = await agent.search_and_compare(query)
            
            if result.get('error'):
                print(f"❌ Error: {result['error']}")
            else:
                print(result['recommendation'])
                
                # Save detailed results to file
                filename = f"search_results_{query.replace(' ', '_')}.json"
                with open(filename, 'w') as f:
                    json.dump(result, f, indent=2, default=str)
                print(f"\n💾 Detailed results saved to: {filename}")
            
        except Exception as e:
            print(f"❌ Failed to search for {query}: {str(e)}")

if __name__ == "__main__":
    asyncio.run(main())