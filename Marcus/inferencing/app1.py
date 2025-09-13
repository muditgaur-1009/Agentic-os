"""
VLLM LangChain Inference Pipeline
A production-ready pipeline for model inference using VLLM with LangChain integration.
"""

import os
import asyncio
import logging
from typing import List, Optional, Dict, Any, Union
from dataclasses import dataclass
from contextlib import asynccontextmanager

from vllm import LLM, SamplingParams
from vllm.engine.async_llm_engine import AsyncLLMEngine
from vllm.engine.arg_utils import AsyncEngineArgs
from langchain.llms.base import LLM as LangChainLLM
from langchain.callbacks.manager import CallbackManagerForLLMRun
from langchain.schema import Generation, LLMResult
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain.memory import ConversationBufferMemory
import torch


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class VLLMConfig:
    """Configuration for VLLM engine"""
    model_path: str
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.9
    max_model_len: int = 4096
    dtype: str = "auto"
    trust_remote_code: bool = False
    seed: int = 42
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int = 512
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0


class VLLMLangChain(LangChainLLM):
    """
    LangChain wrapper for VLLM inference engine
    Supports both sync and async inference
    """
    
    def __init__(self, config: VLLMConfig, use_async: bool = False):
        super().__init__()
        self.config = config
        self.use_async = use_async
        self.llm_engine = None
        self.async_engine = None
        self._initialize_engine()
    
    def _initialize_engine(self):
        """Initialize VLLM engine based on sync/async preference"""
        try:
            if self.use_async:
                self._initialize_async_engine()
            else:
                self._initialize_sync_engine()
            logger.info(f"VLLM engine initialized successfully for model: {self.config.model_path}")
        except Exception as e:
            logger.error(f"Failed to initialize VLLM engine: {e}")
            raise
    
    def _initialize_sync_engine(self):
        """Initialize synchronous VLLM engine"""
        self.llm_engine = LLM(
            model=self.config.model_path,
            tensor_parallel_size=self.config.tensor_parallel_size,
            gpu_memory_utilization=self.config.gpu_memory_utilization,
            max_model_len=self.config.max_model_len,
            dtype=self.config.dtype,
            trust_remote_code=self.config.trust_remote_code,
            seed=self.config.seed
        )
    
    def _initialize_async_engine(self):
        """Initialize asynchronous VLLM engine"""
        engine_args = AsyncEngineArgs(
            model=self.config.model_path,
            tensor_parallel_size=self.config.tensor_parallel_size,
            gpu_memory_utilization=self.config.gpu_memory_utilization,
            max_model_len=self.config.max_model_len,
            dtype=self.config.dtype,
            trust_remote_code=self.config.trust_remote_code,
            seed=self.config.seed
        )
        self.async_engine = AsyncLLMEngine.from_engine_args(engine_args)
    
    def _get_sampling_params(self, **kwargs) -> SamplingParams:
        """Create sampling parameters with overrides"""
        return SamplingParams(
            temperature=kwargs.get('temperature', self.config.temperature),
            top_p=kwargs.get('top_p', self.config.top_p),
            max_tokens=kwargs.get('max_tokens', self.config.max_tokens),
            frequency_penalty=kwargs.get('frequency_penalty', self.config.frequency_penalty),
            presence_penalty=kwargs.get('presence_penalty', self.config.presence_penalty),
            stop=kwargs.get('stop', None)
        )
    
    @property
    def _llm_type(self) -> str:
        return "vllm"
    
    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        """Synchronous inference call"""
        if self.use_async:
            raise ValueError("This engine is configured for async use. Use acall() instead.")
        
        sampling_params = self._get_sampling_params(stop=stop, **kwargs)
        
        try:
            outputs = self.llm_engine.generate([prompt], sampling_params)
            return outputs[0].outputs[0].text.strip()
        except Exception as e:
            logger.error(f"Sync inference failed: {e}")
            raise
    
    async def _acall(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        """Asynchronous inference call"""
        if not self.use_async:
            raise ValueError("This engine is configured for sync use. Use call() instead.")
        
        sampling_params = self._get_sampling_params(stop=stop, **kwargs)
        
        try:
            request_id = f"request_{asyncio.current_task().get_name()}"
            results_generator = self.async_engine.generate(
                prompt, sampling_params, request_id
            )
            
            final_output = None
            async for request_output in results_generator:
                final_output = request_output
            
            return final_output.outputs[0].text.strip()
        except Exception as e:
            logger.error(f"Async inference failed: {e}")
            raise
    
    def generate(
        self,
        prompts: List[str],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> LLMResult:
        """Batch generation for multiple prompts"""
        if self.use_async:
            raise ValueError("Batch generation not supported for async engine")
        
        sampling_params = self._get_sampling_params(stop=stop, **kwargs)
        
        try:
            outputs = self.llm_engine.generate(prompts, sampling_params)
            generations = []
            
            for output in outputs:
                text = output.outputs[0].text.strip()
                generation = Generation(text=text)
                generations.append([generation])
            
            return LLMResult(generations=generations)
        except Exception as e:
            logger.error(f"Batch generation failed: {e}")
            raise


class VLLMInferencePipeline:
    """
    High-level inference pipeline with LangChain integration
    Supports conversation memory, prompt templates, and chains
    """
    
    def __init__(self, config: VLLMConfig, use_async: bool = False):
        self.config = config
        self.use_async = use_async
        self.llm = VLLMLangChain(config, use_async)
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )
        self.chains = {}
        
    def create_chain(
        self,
        name: str,
        template: str,
        input_variables: List[str],
        use_memory: bool = False
    ) -> LLMChain:
        """Create a named LangChain chain with optional memory"""
        prompt = PromptTemplate(
            template=template,
            input_variables=input_variables
        )
        
        memory = self.memory if use_memory else None
        chain = LLMChain(
            llm=self.llm,
            prompt=prompt,
            memory=memory,
            verbose=True
        )
        
        self.chains[name] = chain
        logger.info(f"Created chain '{name}' with memory: {use_memory}")
        return chain
    
    def get_chain(self, name: str) -> LLMChain:
        """Get a named chain"""
        if name not in self.chains:
            raise ValueError(f"Chain '{name}' not found")
        return self.chains[name]
    
    def simple_inference(self, prompt: str, **kwargs) -> str:
        """Simple inference without chains"""
        return self.llm(prompt, **kwargs)
    
    async def simple_inference_async(self, prompt: str, **kwargs) -> str:
        """Simple async inference without chains"""
        if not self.use_async:
            raise ValueError("Engine not configured for async use")
        return await self.llm.acall(prompt, **kwargs)
    
    def batch_inference(self, prompts: List[str], **kwargs) -> List[str]:
        """Batch inference for multiple prompts"""
        result = self.llm.generate(prompts, **kwargs)
        return [gen[0].text for gen in result.generations]
    
    def clear_memory(self):
        """Clear conversation memory"""
        self.memory.clear()
        logger.info("Conversation memory cleared")


# Example usage and demo
def create_example_pipeline() -> VLLMInferencePipeline:
    """Create an example pipeline with common configurations"""
    
    # Configuration - adjust these for your model
    config = VLLMConfig(
        model_path="microsoft/DialoGPT-medium",  # Replace with your model path
        tensor_parallel_size=1,
        gpu_memory_utilization=0.8,
        max_model_len=2048,
        temperature=0.7,
        max_tokens=256
    )
    
    # Create pipeline
    pipeline = VLLMInferencePipeline(config, use_async=False)
    
    # Create example chains
    
    # 1. Simple Q&A chain
    pipeline.create_chain(
        name="qa",
        template="Question: {question}\nAnswer:",
        input_variables=["question"]
    )
    
    # 2. Conversation chain with memory
    pipeline.create_chain(
        name="chat",
        template="""
        You are a helpful AI assistant. Previous conversation:
        {chat_history}
        
        Human: {input}
        Assistant:""",
        input_variables=["input"],
        use_memory=True
    )
    
    # 3. Code generation chain
    pipeline.create_chain(
        name="code",
        template="""
        Generate {language} code for the following task:
        Task: {task}
        
        Requirements:
        {requirements}
        
        Code:""",
        input_variables=["language", "task", "requirements"]
    )
    
    return pipeline


def main():
    """Example usage of the VLLM LangChain pipeline"""
    try:
        # Check GPU availability
        if not torch.cuda.is_available():
            logger.warning("CUDA not available. VLLM requires GPU for optimal performance.")
        
        # Create pipeline
        pipeline = create_example_pipeline()
        
        # Example 1: Simple inference
        print("\n=== Simple Inference ===")
        response = pipeline.simple_inference("What is artificial intelligence?")
        print(f"Response: {response}")
        
        # Example 2: Using Q&A chain
        print("\n=== Q&A Chain ===")
        qa_chain = pipeline.get_chain("qa")
        response = qa_chain.run(question="What is machine learning?")
        print(f"Q&A Response: {response}")
        
        # Example 3: Conversation with memory
        print("\n=== Conversation with Memory ===")
        chat_chain = pipeline.get_chain("chat")
        
        response1 = chat_chain.run(input="Hi, my name is Alice. I'm interested in AI.")
        print(f"Response 1: {response1}")
        
        response2 = chat_chain.run(input="What did I tell you about my interests?")
        print(f"Response 2: {response2}")
        
        # Example 4: Code generation
        print("\n=== Code Generation ===")
        code_chain = pipeline.get_chain("code")
        response = code_chain.run(
            language="Python",
            task="Create a simple web scraper",
            requirements="Use requests and BeautifulSoup libraries"
        )
        print(f"Code Response: {response}")
        
        # Example 5: Batch inference
        print("\n=== Batch Inference ===")
        prompts = [
            "What is Python?",
            "What is JavaScript?",
            "What is machine learning?"
        ]
        responses = pipeline.batch_inference(prompts)
        for i, response in enumerate(responses):
            print(f"Batch Response {i+1}: {response}")
            
    except Exception as e:
        logger.error(f"Pipeline execution failed: {e}")
        raise


async def async_example():
    """Example of async usage"""
    config = VLLMConfig(
        model_path="microsoft/DialoGPT-medium",  # Replace with your model
        temperature=0.7,
        max_tokens=256
    )
    
    pipeline = VLLMInferencePipeline(config, use_async=True)
    
    # Async inference
    response = await pipeline.simple_inference_async("Tell me about async programming")
    print(f"Async Response: {response}")


if __name__ == "__main__":
    # Run sync example
    main()
    
    # Uncomment to run async example
    # asyncio.run(async_example())