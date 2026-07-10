# =====================================================================
# HACKATHON QUICK-IMPORTS CHEAT SHEET
# =====================================================================

import os
import sys
import asyncio
from typing import List, Dict, Any, Literal, Optional
from pydantic import BaseModel, Field
from dotenv import load_dotenv
import streamlit as st

# LangGraph Core Orchestration
from langgraph.graph import StateGraph, END, START
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage
from langchain_core.tools import tool

# Gemini & Tools
from langchain_google_genai import ChatGoogleGenerativeAI
from duckduckgo_search import DDGS

load_dotenv()
print("✅ Imports loaded successfully!")
