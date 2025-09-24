import asyncio
import yfinance as yf
import requests
import json
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from langchain.tools import Tool
from langchain.agents import AgentExecutor
from langchain.schema import BaseMessage
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict
import pandas as pd
from bs4 import BeautifulSoup
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class IPOData:
    """Data class for IPO information"""
    company_name: str
    ticker: str
    listing_date: Optional[str] = None
    issue_price: Optional[float] = None
    listing_price: Optional[float] = None
    market_cap: Optional[float] = None
    pe_ratio: Optional[float] = None
    sector: Optional[str] = None
    exchange: Optional[str] = None
    current_price: Optional[float] = None
    price_change: Optional[float] = None
    volume: Optional[int] = None

class AgentState(TypedDict):
    messages: List[BaseMessage]
    company_name: str
    ticker: str
    ipo_data: Optional[IPOData]
    market_data: Dict[str, Any]
    analysis: Dict[str, Any]
    error_count: int

class IPOAnalysisAgent:
    def __init__(self, openai_api_key: str):
        self.llm = ChatOpenAI(
            api_key=openai_api_key,
            model="gpt-4",
            temperature=0.1
        )
        self.graph = self._build_graph()
        
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow"""
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("get_ticker", self._get_ticker_node)
        workflow.add_node("fetch_ipo_data", self._fetch_ipo_data_node)
        workflow.add_node("get_market_data", self._get_market_data_node)
        workflow.add_node("analyze_ipo", self._analyze_ipo_node)
        workflow.add_node("generate_report", self._generate_report_node)
        workflow.add_node("handle_error", self._handle_error_node)
        
        # Set entry point
        workflow.set_entry_point("get_ticker")
        
        # Add conditional edges
        workflow.add_conditional_edges(
            "get_ticker",
            self._should_retry_ticker,
            {
                "retry": "handle_error",
                "continue": "fetch_ipo_data"
            }
        )
        
        workflow.add_conditional_edges(
            "fetch_ipo_data",
            self._should_continue_analysis,
            {
                "continue": "get_market_data",
                "error": "handle_error"
            }
        )
        
        workflow.add_edge("get_market_data", "analyze_ipo")
        workflow.add_edge("analyze_ipo", "generate_report")
        workflow.add_edge("generate_report", END)
        workflow.add_edge("handle_error", END)
        
        return workflow.compile()
    
    def get_ticker_from_yahoo(self, company_name: str) -> Optional[str]:
        """Get ticker symbol from Yahoo Finance"""
        try:
            # Search for the company
            search_url = f"https://query1.finance.yahoo.com/v1/finance/search"
            params = {
                'q': company_name,
                'quotesCount': 5,
                'newsCount': 0
            }
            
            response = requests.get(search_url, params=params, timeout=10)
            data = response.json()
            
            if 'quotes' in data and data['quotes']:
                # Prioritize Indian exchanges (.NS, .BO)
                for quote in data['quotes']:
                    symbol = quote.get('symbol', '')
                    if '.NS' in symbol or '.BO' in symbol:
                        return symbol
                
                # Fallback to first result
                return data['quotes'][0]['symbol']
                
        except Exception as e:
            logger.error(f"Error fetching ticker from Yahoo: {e}")
            
        return None
    
    def fetch_bse_nse_data(self, ticker: str) -> Dict[str, Any]:
        """Fetch data from BSE/NSE APIs"""
        market_data = {}
        
        try:
            # Use yfinance for NSE/BSE data
            stock = yf.Ticker(ticker)
            info = stock.info
            hist = stock.history(period="1mo")
            
            market_data = {
                'current_price': info.get('currentPrice'),
                'market_cap': info.get('marketCap'),
                'pe_ratio': info.get('trailingPE'),
                'volume': info.get('volume'),
                'sector': info.get('sector'),
                'industry': info.get('industry'),
                'exchange': info.get('exchange'),
                '52_week_high': info.get('fiftyTwoWeekHigh'),
                '52_week_low': info.get('fiftyTwoWeekLow'),
                'price_change': info.get('regularMarketChangePercent'),
                'historical_data': hist.to_dict() if not hist.empty else None
            }
            
        except Exception as e:
            logger.error(f"Error fetching BSE/NSE data: {e}")
            
        return market_data
    
    def scrape_ipo_info(self, company_name: str, ticker: str) -> Dict[str, Any]:
        """Scrape IPO information from various sources"""
        ipo_info = {}
        
        # List of IPO information websites
        sources = [
            f"https://www.moneycontrol.com/ipo/",
            f"https://www.chittorgarh.com/ipo/",
            f"https://www.investorgain.com/report/live-ipo/"
        ]
        
        try:
            # This is a simplified scraping example
            # In practice, you'd need to handle each site's specific structure
            for source in sources:
                try:
                    response = requests.get(source, timeout=10)
                    soup = BeautifulSoup(response.content, 'html.parser')
                    
                    # Extract IPO data (this would need to be customized for each site)
                    # This is a placeholder implementation
                    if company_name.lower() in response.text.lower():
                        ipo_info['found_on'] = source
                        break
                        
                except Exception as e:
                    logger.warning(f"Error scraping {source}: {e}")
                    continue
                    
        except Exception as e:
            logger.error(f"Error in IPO scraping: {e}")
            
        return ipo_info
    
    async def _get_ticker_node(self, state: AgentState) -> AgentState:
        """Node to get ticker symbol"""
        company_name = state.get("company_name", "")
        
        if not company_name:
            state["error_count"] = state.get("error_count", 0) + 1
            return state
            
        ticker = self.get_ticker_from_yahoo(company_name)
        
        if ticker:
            state["ticker"] = ticker
            logger.info(f"Found ticker: {ticker} for {company_name}")
        else:
            state["error_count"] = state.get("error_count", 0) + 1
            logger.warning(f"Ticker not found for {company_name}")
            
        return state
    
    async def _fetch_ipo_data_node(self, state: AgentState) -> AgentState:
        """Node to fetch IPO data"""
        ticker = state.get("ticker", "")
        company_name = state.get("company_name", "")
        
        if not ticker:
            state["error_count"] = state.get("error_count", 0) + 1
            return state
            
        # Fetch market data
        market_data = self.fetch_bse_nse_data(ticker)
        state["market_data"] = market_data
        
        # Scrape IPO information
        ipo_info = self.scrape_ipo_info(company_name, ticker)
        
        # Create IPO data object
        ipo_data = IPOData(
            company_name=company_name,
            ticker=ticker,
            current_price=market_data.get('current_price'),
            market_cap=market_data.get('market_cap'),
            pe_ratio=market_data.get('pe_ratio'),
            sector=market_data.get('sector'),
            exchange=market_data.get('exchange'),
            price_change=market_data.get('price_change'),
            volume=market_data.get('volume')
        )
        
        state["ipo_data"] = ipo_data
        return state
    
    async def _get_market_data_node(self, state: AgentState) -> AgentState:
        """Node to enrich market data"""
        ticker = state.get("ticker", "")
        
        if ticker:
            # Get additional market data
            try:
                stock = yf.Ticker(ticker)
                
                # Get financial data
                financials = stock.financials
                balance_sheet = stock.balance_sheet
                cash_flow = stock.cashflow
                
                additional_data = {
                    'financials': financials.to_dict() if not financials.empty else {},
                    'balance_sheet': balance_sheet.to_dict() if not balance_sheet.empty else {},
                    'cash_flow': cash_flow.to_dict() if not cash_flow.empty else {},
                    'recommendations': stock.recommendations.to_dict() if hasattr(stock, 'recommendations') and stock.recommendations is not None else {}
                }
                
                state["market_data"].update(additional_data)
                
            except Exception as e:
                logger.error(f"Error fetching additional market data: {e}")
                
        return state
    
    async def _analyze_ipo_node(self, state: AgentState) -> AgentState:
        """Node to analyze IPO data"""
        ipo_data = state.get("ipo_data")
        market_data = state.get("market_data", {})
        
        if not ipo_data:
            state["error_count"] = state.get("error_count", 0) + 1
            return state
            
        # Professional market analysis prompt
        analysis_prompt = PromptTemplate(
            input_variables=["company_data", "market_data"],
            template="""
            As a professional market analyst, analyze the following IPO and provide a comprehensive analysis:
            
            Company: {company_data}
            Market Data: {market_data}
            
            Please provide:
            1. STRENGTHS (at least 5 points)
            2. WEAKNESSES (at least 5 points)
            3. Investment Recommendation (BUY/HOLD/SELL with rationale)
            4. Risk Assessment (Low/Medium/High with explanation)
            5. Price Target (12-month outlook)
            6. Key Financial Metrics Analysis
            7. Sector Comparison
            8. Management and Business Model Assessment
            
            Use professional financial terminology and provide specific, actionable insights.
            """
        )
        
        try:
            analysis_input = analysis_prompt.format(
                company_data=str(ipo_data.__dict__),
                market_data=str(market_data)
            )
            
            response = await self.llm.ainvoke(analysis_input)
            
            state["analysis"] = {
                "raw_analysis": response.content,
                "timestamp": datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Error in analysis: {e}")
            state["error_count"] = state.get("error_count", 0) + 1
            
        return state
    
    async def _generate_report_node(self, state: AgentState) -> AgentState:
        """Node to generate final report"""
        analysis = state.get("analysis", {})
        ipo_data = state.get("ipo_data")
        
        report_prompt = PromptTemplate(
            input_variables=["analysis", "company_info"],
            template="""
            Create a professional IPO analysis report based on the following analysis:
            
            Analysis: {analysis}
            Company Info: {company_info}
            
            Format the report as a comprehensive investment research document with:
            
            # IPO ANALYSIS REPORT
            ## Executive Summary
            ## Company Overview  
            ## Financial Analysis
            ## Strengths & Opportunities
            ## Weaknesses & Risks
            ## Investment Recommendation
            ## Conclusion
            
            Use markdown formatting and professional language suitable for institutional investors.
            """
        )
        
        try:
            report_input = report_prompt.format(
                analysis=analysis.get("raw_analysis", ""),
                company_info=str(ipo_data.__dict__) if ipo_data else ""
            )
            
            response = await self.llm.ainvoke(report_input)
            
            state["final_report"] = response.content
            
        except Exception as e:
            logger.error(f"Error generating report: {e}")
            state["final_report"] = "Error generating report. Please try again."
            
        return state
    
    async def _handle_error_node(self, state: AgentState) -> AgentState:
        """Node to handle errors and ask for clarification"""
        error_count = state.get("error_count", 0)
        
        if error_count >= 2:
            state["final_report"] = """
            I'm having trouble finding information about this company. 
            Please provide:
            1. The exact company name
            2. The stock ticker symbol (if known)
            3. The exchange where it's listed (NSE/BSE)
            
            Example: "Zomato Limited" or "ZOMATO.NS"
            """
        else:
            state["final_report"] = f"""
            Could not find ticker symbol for the company. 
            Please provide the exact company name or ticker symbol.
            
            Attempt {error_count + 1} of 2.
            """
            
        return state
    
    def _should_retry_ticker(self, state: AgentState) -> str:
        """Conditional edge function for ticker retrieval"""
        ticker = state.get("ticker")
        error_count = state.get("error_count", 0)
        
        if not ticker and error_count < 2:
            return "retry"
        elif not ticker and error_count >= 2:
            return "retry"
        else:
            return "continue"
    
    def _should_continue_analysis(self, state: AgentState) -> str:
        """Conditional edge function for continuing analysis"""
        ipo_data = state.get("ipo_data")
        error_count = state.get("error_count", 0)
        
        if not ipo_data or error_count > 0:
            return "error"
        else:
            return "continue"
    
    async def analyze_ipo(self, company_name: str) -> str:
        """Main function to analyze IPO"""
        initial_state = AgentState(
            messages=[],
            company_name=company_name,
            ticker="",
            ipo_data=None,
            market_data={},
            analysis={},
            error_count=0
        )
        
        try:
            result = await self.graph.ainvoke(initial_state)
            return result.get("final_report", "Analysis could not be completed.")
            
        except Exception as e:
            logger.error(f"Error in IPO analysis: {e}")
            return f"Error analyzing IPO: {str(e)}"

# Usage example and main execution
async def main():
    """Example usage of the IPO Analysis Agent"""
    
    # Initialize the agent (replace with your OpenAI API key)
    agent = IPOAnalysisAgent(openai_api_key="your-openai-api-key")
    
    # Example companies to analyze
    companies = ["Zomato", "Nykaa", "Paytm", "PolicyBazaar"]
    
    for company in companies:
        print(f"\n{'='*50}")
        print(f"Analyzing IPO: {company}")
        print(f"{'='*50}")
        
        report = await agent.analyze_ipo(company)
        print(report)
        
        # Add delay between requests
        await asyncio.sleep(2)

# Interactive CLI version
class IPOAnalyzerCLI:
    def __init__(self):
        self.agent = None
        
    def setup_agent(self):
        """Setup the agent with API key"""
        api_key = input("Enter your OpenAI API key: ").strip()
        self.agent = IPOAnalysisAgent(api_key)
        print("✅ Agent initialized successfully!")
        
    async def run(self):
        """Run the interactive CLI"""
        print("🚀 IPO Analysis Agent")
        print("=" * 30)
        
        if not self.agent:
            self.setup_agent()
            
        while True:
            print("\nOptions:")
            print("1. Analyze IPO")
            print("2. Bulk Analysis")
            print("3. Exit")
            
            choice = input("\nChoose an option (1-3): ").strip()
            
            if choice == "1":
                company = input("Enter company name: ").strip()
                if company:
                    print(f"\n🔍 Analyzing {company}...")
                    report = await self.agent.analyze_ipo(company)
                    print("\n" + "="*50)
                    print("ANALYSIS REPORT")
                    print("="*50)
                    print(report)
                    
            elif choice == "2":
                companies_input = input("Enter company names (comma-separated): ").strip()
                companies = [c.strip() for c in companies_input.split(",") if c.strip()]
                
                for company in companies:
                    print(f"\n🔍 Analyzing {company}...")
                    report = await self.agent.analyze_ipo(company)
                    print(f"\n{'='*50}")
                    print(f"REPORT FOR {company.upper()}")
                    print("="*50)
                    print(report)
                    await asyncio.sleep(1)  # Rate limiting
                    
            elif choice == "3":
                print("👋 Goodbye!")
                break
                
            else:
                print("❌ Invalid choice. Please try again.")

if __name__ == "__main__":
    # Run interactive CLI
    cli = IPOAnalyzerCLI()
    asyncio.run(cli.run())