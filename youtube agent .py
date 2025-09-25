"""
YouTube Video Agent using LangGraph
A comprehensive agent that can search, analyze, and summarize YouTube videos
"""

import os
import asyncio
from typing import TypedDict, List, Dict, Any, Optional
from dataclasses import dataclass
from enum import Enum

from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolExecutor, ToolInvocation
from langchain_openai import ChatOpenAI
from langchain.tools import BaseTool
from langchain.schema import HumanMessage, AIMessage
from pydantic import BaseModel, Field

import requests
import json
import re
from urllib.parse import urlparse, parse_qs
from youtube_transcript_api import YouTubeTranscriptApi
from googleapiclient.discovery import build

# Configuration
class Config:
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY")  # Get from Google Cloud Console
    
# Data Models
@dataclass
class VideoInfo:
    video_id: str
    title: str
    description: str
    duration: str
    view_count: int
    upload_date: str
    channel_name: str
    thumbnail_url: str
    transcript: Optional[str] = None

class AgentState(TypedDict):
    messages: List[Dict[str, Any]]
    current_task: str
    video_info: Optional[VideoInfo]
    search_results: List[Dict[str, Any]]
    transcript: Optional[str]
    summary: Optional[str]
    analysis: Optional[str]
    error: Optional[str]

# YouTube API Tools
class YouTubeSearchTool(BaseTool):
    name = "youtube_search"
    description = "Search for YouTube videos based on a query"
    
    def __init__(self):
        super().__init__()
        self.youtube = build('youtube', 'v3', developerKey=Config.YOUTUBE_API_KEY)
    
    def _run(self, query: str, max_results: int = 5) -> List[Dict[str, Any]]:
        try:
            request = self.youtube.search().list(
                q=query,
                part='snippet',
                type='video',
                maxResults=max_results,
                order='relevance'
            )
            response = request.execute()
            
            results = []
            for item in response['items']:
                video_info = {
                    'video_id': item['id']['videoId'],
                    'title': item['snippet']['title'],
                    'description': item['snippet']['description'],
                    'channel_name': item['snippet']['channelTitle'],
                    'upload_date': item['snippet']['publishedAt'],
                    'thumbnail_url': item['snippet']['thumbnails']['default']['url']
                }
                results.append(video_info)
            
            return results
        except Exception as e:
            return [{"error": f"Search failed: {str(e)}"}]

class YouTubeInfoTool(BaseTool):
    name = "youtube_info"
    description = "Get detailed information about a specific YouTube video"
    
    def __init__(self):
        super().__init__()
        self.youtube = build('youtube', 'v3', developerKey=Config.YOUTUBE_API_KEY)
    
    def _run(self, video_id: str) -> Dict[str, Any]:
        try:
            request = self.youtube.videos().list(
                part='snippet,statistics,contentDetails',
                id=video_id
            )
            response = request.execute()
            
            if not response['items']:
                return {"error": "Video not found"}
            
            item = response['items'][0]
            snippet = item['snippet']
            statistics = item['statistics']
            content_details = item['contentDetails']
            
            return {
                'video_id': video_id,
                'title': snippet['title'],
                'description': snippet['description'],
                'channel_name': snippet['channelTitle'],
                'upload_date': snippet['publishedAt'],
                'duration': content_details['duration'],
                'view_count': int(statistics.get('viewCount', 0)),
                'like_count': int(statistics.get('likeCount', 0)),
                'comment_count': int(statistics.get('commentCount', 0)),
                'thumbnail_url': snippet['thumbnails']['maxres']['url'] if 'maxres' in snippet['thumbnails'] else snippet['thumbnails']['high']['url']
            }
        except Exception as e:
            return {"error": f"Failed to get video info: {str(e)}"}

class YouTubeTranscriptTool(BaseTool):
    name = "youtube_transcript"
    description = "Get the transcript of a YouTube video"
    
    def _run(self, video_id: str) -> Dict[str, Any]:
        try:
            transcript_list = YouTubeTranscriptApi.get_transcript(video_id)
            
            # Combine all transcript segments
            full_transcript = " ".join([segment['text'] for segment in transcript_list])
            
            return {
                'transcript': full_transcript,
                'segments': transcript_list[:10],  # First 10 segments for preview
                'total_segments': len(transcript_list)
            }
        except Exception as e:
            return {"error": f"Failed to get transcript: {str(e)}"}

class YouTubeURLTool(BaseTool):
    name = "extract_video_id"
    description = "Extract video ID from YouTube URL"
    
    def _run(self, url: str) -> str:
        try:
            parsed_url = urlparse(url)
            if parsed_url.hostname == 'youtu.be':
                return parsed_url.path[1:]
            elif parsed_url.hostname in ('www.youtube.com', 'youtube.com'):
                if parsed_url.path == '/watch':
                    return parse_qs(parsed_url.query)['v'][0]
                elif parsed_url.path[:7] == '/embed/':
                    return parsed_url.path.split('/')[2]
                elif parsed_url.path[:3] == '/v/':
                    return parsed_url.path.split('/')[2]
            return ""
        except:
            return ""

# Agent Nodes
class YouTubeAgent:
    def __init__(self):
        self.llm = ChatOpenAI(
            temperature=0.1,
            model="gpt-4",
            api_key=Config.OPENAI_API_KEY
        )
        
        # Initialize tools
        self.tools = [
            YouTubeSearchTool(),
            YouTubeInfoTool(),
            YouTubeTranscriptTool(),
            YouTubeURLTool()
        ]
        
        self.tool_executor = ToolExecutor(self.tools)
        
        # Build the graph
        self.graph = self._build_graph()
    
    def _build_graph(self) -> StateGraph:
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("router", self.router_node)
        workflow.add_node("search_videos", self.search_videos_node)
        workflow.add_node("get_video_info", self.get_video_info_node)
        workflow.add_node("get_transcript", self.get_transcript_node)
        workflow.add_node("analyze_video", self.analyze_video_node)
        workflow.add_node("summarize_content", self.summarize_content_node)
        
        # Set entry point
        workflow.set_entry_point("router")
        
        # Add conditional edges
        workflow.add_conditional_edges(
            "router",
            self.route_decision,
            {
                "search": "search_videos",
                "analyze_url": "get_video_info",
                "analyze_video": "analyze_video",
                "end": END
            }
        )
        
        workflow.add_edge("search_videos", "get_video_info")
        workflow.add_edge("get_video_info", "get_transcript")
        workflow.add_edge("get_transcript", "analyze_video")
        workflow.add_edge("analyze_video", "summarize_content")
        workflow.add_edge("summarize_content", END)
        
        return workflow.compile()
    
    def router_node(self, state: AgentState) -> AgentState:
        """Route the request based on user input"""
        last_message = state["messages"][-1]["content"]
        
        # Determine the task type
        if "search" in last_message.lower() or "find" in last_message.lower():
            state["current_task"] = "search"
        elif "youtube.com" in last_message or "youtu.be" in last_message:
            state["current_task"] = "analyze_url"
        elif state.get("video_info"):
            state["current_task"] = "analyze_video"
        else:
            state["current_task"] = "search"
        
        return state
    
    def route_decision(self, state: AgentState) -> str:
        """Decide which path to take based on current task"""
        task = state.get("current_task", "search")
        
        if task == "search":
            return "search"
        elif task == "analyze_url":
            return "analyze_url"
        elif task == "analyze_video":
            return "analyze_video"
        else:
            return "end"
    
    def search_videos_node(self, state: AgentState) -> AgentState:
        """Search for YouTube videos"""
        try:
            query = state["messages"][-1]["content"]
            search_tool = YouTubeSearchTool()
            results = search_tool._run(query)
            
            state["search_results"] = results
            
            if results and not results[0].get("error"):
                # Use the first result
                first_result = results[0]
                state["video_info"] = VideoInfo(**first_result)
            
        except Exception as e:
            state["error"] = f"Search failed: {str(e)}"
        
        return state
    
    def get_video_info_node(self, state: AgentState) -> AgentState:
        """Get detailed video information"""
        try:
            # Extract video ID if URL is provided
            last_message = state["messages"][-1]["content"]
            video_id = None
            
            if "youtube.com" in last_message or "youtu.be" in last_message:
                url_tool = YouTubeURLTool()
                video_id = url_tool._run(last_message)
            elif state.get("video_info"):
                video_id = state["video_info"].video_id
            elif state.get("search_results"):
                video_id = state["search_results"][0]["video_id"]
            
            if video_id:
                info_tool = YouTubeInfoTool()
                video_data = info_tool._run(video_id)
                
                if not video_data.get("error"):
                    state["video_info"] = VideoInfo(**video_data)
                else:
                    state["error"] = video_data["error"]
            else:
                state["error"] = "No valid video ID found"
                
        except Exception as e:
            state["error"] = f"Failed to get video info: {str(e)}"
        
        return state
    
    def get_transcript_node(self, state: AgentState) -> AgentState:
        """Get video transcript"""
        try:
            if state.get("video_info"):
                transcript_tool = YouTubeTranscriptTool()
                transcript_data = transcript_tool._run(state["video_info"].video_id)
                
                if not transcript_data.get("error"):
                    state["transcript"] = transcript_data["transcript"]
                    if state["video_info"]:
                        state["video_info"].transcript = transcript_data["transcript"]
                else:
                    state["error"] = f"Transcript not available: {transcript_data['error']}"
            
        except Exception as e:
            state["error"] = f"Failed to get transcript: {str(e)}"
        
        return state
    
    def analyze_video_node(self, state: AgentState) -> AgentState:
        """Analyze the video content"""
        try:
            if state.get("video_info"):
                video_info = state["video_info"]
                
                analysis_prompt = f"""
                Analyze this YouTube video:
                
                Title: {video_info.title}
                Channel: {video_info.channel_name}
                Views: {video_info.view_count:,}
                Duration: {video_info.duration}
                Upload Date: {video_info.upload_date}
                
                Description: {video_info.description[:500]}...
                
                {"Transcript: " + video_info.transcript[:1000] + "..." if video_info.transcript else "No transcript available"}
                
                Provide a comprehensive analysis including:
                1. Main topics covered
                2. Target audience
                3. Content quality assessment
                4. Key insights or takeaways
                5. Strengths and weaknesses
                """
                
                response = self.llm.invoke([HumanMessage(content=analysis_prompt)])
                state["analysis"] = response.content
                
        except Exception as e:
            state["error"] = f"Analysis failed: {str(e)}"
        
        return state
    
    def summarize_content_node(self, state: AgentState) -> AgentState:
        """Create a final summary"""
        try:
            if state.get("video_info") and state.get("analysis"):
                video_info = state["video_info"]
                
                summary_prompt = f"""
                Create a concise summary of this YouTube video analysis:
                
                Video: {video_info.title} by {video_info.channel_name}
                
                Analysis: {state["analysis"]}
                
                Provide a brief, actionable summary that highlights:
                - What the video is about
                - Who should watch it
                - Key value propositions
                - Main takeaways
                
                Keep it under 200 words.
                """
                
                response = self.llm.invoke([HumanMessage(content=summary_prompt)])
                state["summary"] = response.content
                
        except Exception as e:
            state["error"] = f"Summarization failed: {str(e)}"
        
        return state
    
    async def run(self, user_input: str) -> Dict[str, Any]:
        """Run the agent with user input"""
        initial_state = {
            "messages": [{"role": "user", "content": user_input}],
            "current_task": "",
            "video_info": None,
            "search_results": [],
            "transcript": None,
            "summary": None,
            "analysis": None,
            "error": None
        }
        
        # Run the graph
        result = await self.graph.ainvoke(initial_state)
        
        return {
            "video_info": result.get("video_info"),
            "analysis": result.get("analysis"),
            "summary": result.get("summary"),
            "error": result.get("error")
        }

# Usage Example
async def main():
    # Initialize the agent
    agent = YouTubeAgent()
    
    # Example 1: Search for videos
    print("=== Searching for Python tutorials ===")
    result1 = await agent.run("search for python programming tutorials")
    if result1["summary"]:
        print(f"Summary: {result1['summary']}")
    
    # Example 2: Analyze specific video
    print("\n=== Analyzing specific video ===")
    result2 = await agent.run("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
    if result2["analysis"]:
        print(f"Analysis: {result2['analysis'][:500]}...")
    
    if result2["error"]:
        print(f"Error: {result2['error']}")

# CLI Interface
def run_cli():
    """Simple CLI interface for the YouTube agent"""
    print("YouTube Video Agent")
    print("==================")
    print("Commands:")
    print("- Search: 'search for [query]'")
    print("- Analyze URL: paste any YouTube URL")
    print("- Type 'quit' to exit")
    print()
    
    agent = YouTubeAgent()
    
    while True:
        user_input = input("Enter command: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            break
        
        if not user_input:
            continue
        
        try:
            # Run synchronously for CLI
            result = asyncio.run(agent.run(user_input))
            
            if result["error"]:
                print(f"❌ Error: {result['error']}")
                continue
            
            if result["video_info"]:
                video = result["video_info"]
                print(f"\n🎥 Video: {video.title}")
                print(f"📺 Channel: {video.channel_name}")
                print(f"👀 Views: {video.view_count:,}")
                print(f"⏱️ Duration: {video.duration}")
            
            if result["summary"]:
                print(f"\n📋 Summary:")
                print(result["summary"])
            
            if result["analysis"]:
                print(f"\n🔍 Analysis:")
                print(result["analysis"][:300] + "..." if len(result["analysis"]) > 300 else result["analysis"])
        
        except Exception as e:
            print(f"❌ An error occurred: {str(e)}")
        
        print("\n" + "="*50 + "\n")

if __name__ == "__main__":
    # Set up environment variables
    print("Make sure to set these environment variables:")
    print("export OPENAI_API_KEY='your-openai-api-key'")
    print("export YOUTUBE_API_KEY='your-youtube-api-key'")
    print()
    
    # Run the CLI
    run_cli()