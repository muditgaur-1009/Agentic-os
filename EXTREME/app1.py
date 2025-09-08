import torch
import numpy as np
import subprocess
import shlex
import re
import os
import json
from typing import TypedDict, Annotated
from operator import add
from langgraph.graph import StateGraph, END
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import tool
from transformers import pipeline
import sounddevice as sd

# --- 1. CONFIGURATION & STATE ---
# Note: You must have Ollama and a model (e.g., 'mistral:latest') running locally.

# Define the state for the LangGraph
class AgentState(TypedDict):
    """The state of the agentic system for each turn."""
    user_input: str
    plan: str
    tool_output: str
    final_response: str
    intermediate_steps: Annotated[list, add]

# --- 2. COMPONENTS ---

# 2.1. Voice I/O
class VoiceIO:
    """Handles Speech-to-Text and Text-to-Speech using Hugging Face models."""
    def __init__(self, stt_model="openai/whisper-large-v3", tts_model="tts_models/en/ljspeech/tacotron2-DDC"):
        self.stt_pipe = pipeline("automatic-speech-recognition", model=stt_model, device=0 if torch.cuda.is_available() else "cpu")
        self.tts_pipe = pipeline("text-to-speech", model=tts_model, device=0 if torch.cuda.is_available() else "cpu")

    def listen_and_transcribe(self, duration=5, samplerate=16000):
        print("Listening...")
        audio = sd.rec(int(duration * samplerate), samplerate=samplerate, channels=1, dtype='float32')
        sd.wait()
        audio_int16 = (audio * 32767).astype(np.int16)
        return self.stt_pipe({"raw": audio_int16, "sampling_rate": samplerate})["text"]

    def speak(self, text):
        print("Speaking...")
        audio_data = self.tts_pipe(text)["audio"]
        sd.play(audio_data, self.tts_pipe.sampling_rate)
        sd.wait()

# 2.2. Ollama LLM Wrapper
class OllamaLLM:
    """Manages interaction with the local Ollama LLM."""
    def __init__(self, model="mistral:latest"):
        self.llm = ChatOllama(model=model, format="json") # Instruct LLM to output JSON

    def get_plan(self, user_input, context="", history=""):
        """Prompts the LLM to generate a structured plan."""
        system_prompt = f"""
        You are Jarvis, a transparent offline assistant. Your task is to analyze user requests and produce a structured JSON plan.
        Always offer a short justification for actions and ask before destructive operations.
        
        USER: {user_input}
        
        CONTEXT:
        {context}
        
        HISTORY:
        {history}
        
        INSTRUCTIONS:
        1. Classify the user's intent into one of: "chat", "info_query", "os_command".
        2. If the intent is "os_command", produce a plan with steps and a safety_score (0-1). A score > 0.5 requires human confirmation.
        3. Output a single JSON object.
        
        Example JSON for an OS command:
        {{
          "intent": "os_command",
          "plan": [
            {{"type":"confirm","payload":"Will delete files older than 30 days in /tmp. Proceed?"}},
            {{"type":"cmd","payload":"find /tmp -type f -mtime +30 -print -delete"}}
          ],
          "safety_score": 0.8,
          "explain":"Clean temporary files to free disk space."
        }}
        
        Example JSON for a chat response:
        {{
          "intent": "chat",
          "final_response": "Hello, how can I help you today?"
        }}
        """
        
        prompt_template = PromptTemplate.from_template(system_prompt)
        chain = prompt_template | self.llm
        return chain.invoke({"user_input": user_input, "context": context, "history": history})

# 2.3. Tools & Executor
ALLOWLIST = [
    re.compile(r"^ls\b"),
    re.compile(r"^cat\b"),
    re.compile(r"^find\b"),
]

@tool
def safe_exec(cmd: str):
    """
    Executes a shell command in a sandboxed, allowed manner.
    Input must be a single, complete command string.
    """
    if not any(pat.match(shlex.split(cmd)[0]) for pat in ALLOWLIST):
        return f"ERROR: Command not in allowlist. Allowed commands: {', '.join([p.pattern for p in ALLOWLIST])}"
    
    sanitized_cmd = cmd.replace(";", "").replace("&&", "").replace("||", "")
    
    try:
        result = subprocess.run(
            shlex.split(sanitized_cmd),
            capture_output=True,
            text=True,
            timeout=10,
        )
        return result.stdout.strip()
    except Exception as e:
        return f"Execution failed: {e}"

# --- 3. LANGGRAPH AGENT GRAPH ---

# The router logic is now a function that returns a string
def router_node(state):
    """Decides which path to take based on the user's input."""
    # Use a simple, rule-based approach for this consolidated example
    user_input = state["user_input"].lower()
    if "delete" in user_input or "find" in user_input or "list" in user_input:
        print("Routing to planner...")
        return "planner"
    else:
        print("Routing to chat...")
        return "chat_response"

def planner_node(state):
    """Uses the LLM to create a structured plan for OS commands."""
    llm = OllamaLLM()
    plan = llm.get_plan(state["user_input"])
    return {"plan": plan["content"], "intermediate_steps": [f"Plan generated: {plan['content']}"]}

def executor_node(state):
    """Executes the commands specified in the plan."""
    try:
        plan_data = json.loads(state["plan"])
        results = []
        for step in plan_data["plan"]:
            if step["type"] == "cmd":
                tool_output = safe_exec.invoke({"cmd": step["payload"]})
                results.append(tool_output)
            # You'd add logic for "confirm" prompts here
        return {"tool_output": "\n".join(results), "intermediate_steps": [f"Execution result: {results}"]}
    except json.JSONDecodeError:
        return {"tool_output": "Error: Invalid plan format from LLM.", "intermediate_steps": ["Plan parsing error."]}
    
def chat_response_node(state):
    """Generates a conversational response."""
    llm = OllamaLLM()
    response = llm.get_plan(state["user_input"])
    
    try:
        response_data = json.loads(response["content"])
        final_response = response_data.get("final_response", "I'm sorry, I don't know how to respond to that.")
    except json.JSONDecodeError:
        final_response = "I had a problem understanding your request."

    return {"final_response": final_response}

# Build the graph
workflow = StateGraph(AgentState)
workflow.add_node("router", router_node)
workflow.add_node("planner", planner_node)
workflow.add_node("executor", executor_node)
workflow.add_node("chat_response", chat_response_node)

# Define the conditional edge from 'router'
workflow.add_conditional_edges(
    "router", 
    router_node, # The router node function itself acts as the conditional function
    {
        "planner": "planner",
        "chat_response": "chat_response"
    }
)

# Define the unconditional edges
workflow.add_edge("planner", "executor")
workflow.add_edge("executor", END) # The process ends after execution
workflow.add_edge("chat_response", END) # The chat response is the final output

# Set the entry point
workflow.set_entry_point("router")

# Compile the graph
app = workflow.compile()

# --- 4. MAIN EXECUTION LOOP ---
if __name__ == "__main__":
    voice_io = VoiceIO()
    
    # Main loop
    while True:
        try:
            transcribed_text = voice_io.listen_and_transcribe()
            if transcribed_text.lower().strip() in ["exit", "quit", "stop"]:
                break
            
            print(f"You said: {transcribed_text}")
            
            # The LangGraph `invoke` method now handles the entire flow based on the graph definition
            result = app.invoke({"user_input": transcribed_text})

            final_text = result["final_response"]
            voice_io.speak(final_text)

        except Exception as e:
            print(f"An error occurred: {e}")
            voice_io.speak("I'm sorry, an error occurred. Please try again.")