from dotenv import load_dotenv
import os
import operator

from langgraph.graph import StateGraph, START, END
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.output_parsers import PydanticOutputParser
from langgraph.graph.message import add_messages
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field
from typing import TypedDict, Annotated, Literal
from langchain_core.messages import HumanMessage, BaseMessage
from langgraph.checkpoint.memory import MemorySaver



load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    raise ValueError("GROQ_API_KEY not found in .env file")


# -----------------------------
# Initialize LLM
# -----------------------------
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
)

class ChatMsg(TypedDict):

    message: Annotated[list[BaseMessage], add_messages]


def gen_response(state: ChatMsg):

    response = llm.invoke(state["message"])

    return {
        "message": [response]
    }


checkpoint = MemorySaver()
graph = StateGraph(ChatMsg)

graph.add_node('gen_response', gen_response)

graph.add_edge(START, 'gen_response')
graph.add_edge('gen_response', END)

workflow = graph.compile(checkpointer=checkpoint)




