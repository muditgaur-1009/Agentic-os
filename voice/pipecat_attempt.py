#!/usr/bin/env python3
"""
Pipecat + Ollama Voice Bot with CLI Control
A conversational AI voice bot that uses Ollama for text generation,
with speech-to-text and text-to-speech capabilities.
"""

import asyncio
import argparse
import logging
import signal
import sys
import json
from typing import Optional, AsyncGenerator

import requests
import aiohttp

# Pipecat imports - using correct structure
from pipecat.frames.frames import (
    Frame,
    AudioRawFrame,
    TextFrame,
    TranscriptionFrame,
    TTSSpeakFrame,
    EndFrame,
    SystemFrame,
    LLMMessagesFrame,
    LLMResponseStartFrame,
    LLMResponseEndFrame
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineTask, PipelineParams
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.ai_services import LLMService

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class OllamaLLMService(LLMService):
    """Custom Ollama LLM Service for Pipecat"""
    
    def __init__(self, model: str = "llama2", base_url: str = "http://localhost:11434", **kwargs):
        super().__init__(**kwargs)
        self.model = model
        self.base_url = base_url
        self._conversation_history = []
        
    async def _process_context(self, context) -> AsyncGenerator[Frame, None]:
        """Process the conversation context and generate response"""
        try:
            # Extract messages from context
            messages = context.messages if hasattr(context, 'messages') else []
            
            # Convert to simple format for Ollama
            conversation = []
            for msg in messages:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                conversation.append(f"{role}: {content}")
            
            # Get the latest user message
            if conversation:
                prompt = conversation[-1] if conversation[-1].startswith("user:") else "user: Hello"
            else:
                prompt = "user: Hello"
            
            # Generate response
            response_text = await self._generate_ollama_response(prompt)
            
            # Yield response frames
            yield LLMResponseStartFrame()
            yield TextFrame(response_text)
            yield LLMResponseEndFrame()
            
        except Exception as e:
            logger.error(f"Error in _process_context: {e}")
            yield TextFrame("I'm sorry, I encountered an error processing your request.")
    
    async def _generate_ollama_response(self, prompt: str) -> str:
        """Generate response using Ollama API"""
        try:
            # Build conversation context
            context = "\n".join(self._conversation_history[-10:])  # Last 10 messages
            full_prompt = f"{context}\n{prompt}" if context else prompt
            
            payload = {
                "model": self.model,
                "prompt": full_prompt,
                "stream": False,
                "options": {
                    "temperature": 0.7,
                    "top_p": 0.9,
                }
            }
            
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{self.base_url}/api/generate",
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=30)
                ) as response:
                    
                    if response.status == 200:
                        result = await response.json()
                        response_text = result.get("response", "").strip()
                        
                        # Update conversation history
                        self._conversation_history.append(prompt)
                        self._conversation_history.append(f"assistant: {response_text}")
                        
                        return response_text
                    else:
                        logger.error(f"Ollama API error: {response.status}")
                        return "I'm having trouble connecting to the AI model."
                        
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return "I encountered an error while processing your request."

class SimpleSTTProcessor(FrameProcessor):
    """Simple STT processor for demonstration"""
    
    def __init__(self):
        super().__init__()
        self._buffer = []
    
    async def process_frame(self, frame: Frame, direction: FrameDirection) -> AsyncGenerator[Frame, None]:
        if isinstance(frame, AudioRawFrame):
            # In a real implementation, this would process audio
            # For now, we'll simulate with text input
            yield frame
        else:
            yield frame

class SimpleTTSProcessor(FrameProcessor):
    """Simple TTS processor for demonstration"""
    
    async def process_frame(self, frame: Frame, direction: FrameDirection) -> AsyncGenerator[Frame, None]:
        if isinstance(frame, TextFrame):
            logger.info(f"🔊 Bot says: {frame.text}")
            # In a real implementation, this would convert to audio
            yield TTSSpeakFrame(frame.text)
        else:
            yield frame

class TextInputProcessor(FrameProcessor):
    """Process text input from CLI"""
    
    def __init__(self):
        super().__init__()
        self._input_queue = asyncio.Queue()
    
    async def add_text_input(self, text: str):
        """Add text input to be processed"""
        await self._input_queue.put(text)
    
    async def process_frame(self, frame: Frame, direction: FrameDirection) -> AsyncGenerator[Frame, None]:
        # Check for text input
        try:
            while not self._input_queue.empty():
                text = await self._input_queue.get()
                logger.info(f"👤 User: {text}")
                yield TextFrame(text)
        except asyncio.QueueEmpty:
            pass
        
        yield frame

class VoiceBotCLI:
    """CLI Controller for the Voice Bot"""
    
    def __init__(self):
        self.runner: Optional[PipelineRunner] = None
        self.task: Optional[PipelineTask] = None
        self.text_processor: Optional[TextInputProcessor] = None
        self.should_exit = False
        
    async def start_bot(self, args):
        """Start the voice bot with given configuration"""
        try:
            logger.info(f"Starting bot with Ollama model: {args.ollama_model}")
            
            # Test Ollama connection
            if not await self._test_ollama_connection(args.ollama_url, args.ollama_model):
                return False
            
            # Initialize services
            ollama_service = OllamaLLMService(
                model=args.ollama_model,
                base_url=args.ollama_url
            )
            
            # Create processors
            self.text_processor = TextInputProcessor()
            stt_processor = SimpleSTTProcessor()
            tts_processor = SimpleTTSProcessor()
            
            # Build pipeline
            pipeline = Pipeline([
                self.text_processor,     # Input text
                ollama_service,          # Generate AI response
                tts_processor,           # Output response
            ])
            
            # Create and start task
            task = PipelineTask(
                pipeline,
                PipelineParams(allow_interruptions=True)
            )
            
            self.runner = PipelineRunner()
            self.task = task
            
            logger.info("✅ Voice bot started successfully!")
            logger.info("💬 Type your messages and press Enter to chat")
            logger.info("🚪 Type 'quit', 'exit', or press Ctrl+C to stop")
            print()
            
            # Start the pipeline
            await self.runner.run(task)
            
        except Exception as e:
            logger.error(f"Error starting bot: {e}")
            return False
        
        return True
    
    async def _test_ollama_connection(self, url: str, model: str) -> bool:
        """Test connection to Ollama server"""
        try:
            async with aiohttp.ClientSession() as session:
                # Check if server is running
                async with session.get(f"{url}/api/tags", timeout=aiohttp.ClientTimeout(total=5)) as response:
                    if response.status != 200:
                        logger.error("❌ Cannot connect to Ollama server")
                        logger.error("   Make sure Ollama is running: ollama serve")
                        return False
                    
                    result = await response.json()
                    models = result.get("models", [])
                    model_names = [m["name"].split(":")[0] for m in models]
                    
                    if model not in model_names:
                        logger.warning(f"⚠️  Model '{model}' not found")
                        logger.warning(f"   Available models: {model_names}")
                        logger.warning(f"   Pull the model: ollama pull {model}")
                        return False
                    
                    logger.info(f"✅ Connected to Ollama server")
                    logger.info(f"🤖 Using model: {model}")
                    return True
                    
        except Exception as e:
            logger.error(f"❌ Error connecting to Ollama: {e}")
            logger.error("   Make sure Ollama is running: ollama serve")
            return False
    
    async def handle_user_input(self):
        """Handle user input from CLI"""
        while not self.should_exit:
            try:
                # Get user input
                user_input = await asyncio.get_event_loop().run_in_executor(
                    None, input, "You: "
                )
                
                if user_input.lower().strip() in ['quit', 'exit', 'q']:
                    logger.info("👋 Goodbye!")
                    await self.stop_bot()
                    break
                
                if user_input.strip():
                    # Send input to the bot
                    if self.text_processor:
                        await self.text_processor.add_text_input(user_input.strip())
                
            except EOFError:
                logger.info("👋 Goodbye!")
                await self.stop_bot()
                break
            except KeyboardInterrupt:
                logger.info("👋 Goodbye!")
                await self.stop_bot()
                break
            except Exception as e:
                logger.error(f"Error handling input: {e}")
    
    async def stop_bot(self):
        """Stop the voice bot"""
        self.should_exit = True
        
        if self.task:
            await self.task.queue_frame(EndFrame())

async def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="Pipecat + Ollama Voice Bot")
    
    # Ollama settings
    parser.add_argument("--ollama-model", default="llama2",
                       help="Ollama model to use (default: llama2)")
    parser.add_argument("--ollama-url", default="http://localhost:11434",
                       help="Ollama server URL (default: http://localhost:11434)")
    
    # Bot behavior
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="Enable verbose logging")
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Initialize and start bot
    cli = VoiceBotCLI()
    
    # Set up signal handlers
    def signal_handler(signum, frame):
        logger.info("Received signal, shutting down...")
        asyncio.create_task(cli.stop_bot())
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    try:
        print("🤖 Pipecat + Ollama Voice Bot")
        print("=" * 40)
        
        # Start bot and input handler concurrently
        bot_task = asyncio.create_task(cli.start_bot(args))
        input_task = asyncio.create_task(cli.handle_user_input())
        
        # Wait for either task to complete
        done, pending = await asyncio.wait(
            [bot_task, input_task],
            return_when=asyncio.FIRST_COMPLETED
        )
        
        # Cancel remaining tasks
        for task in pending:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        
        # Check if bot started successfully
        if bot_task in done and bot_task.result() is False:
            return 1
        
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
        await cli.stop_bot()
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(asyncio.run(main()))