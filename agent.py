import re
from typing import Literal, TypedDict

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

load_dotenv()


class AgentState(TypedDict):
    user_message: str
    intent: str
    response: str
    num1: float
    num2: float


class IntentStructure(BaseModel):
    intent: Literal[
        "addition_node",
        "subtraction_node",
        "multiplication_node",
        "division_node",
        "number_error",
        "general_query",
        "clarification_required",
    ] = Field(description="Identified user intent")

    num1: float | None = Field(
        default=None,
        description="First number in the calculation, or None if unavailable",
    )

    num2: float | None = Field(
        default=None,
        description="Second number in the calculation, or None if unavailable",
    )

    response: str | None = Field(
        default=None,
        description="A helpful response for general queries, clarification, or invalid input",
    )


builder = StateGraph(AgentState)
llm = ChatOpenAI(model="gpt-4.1-mini")
calculator_llm = llm.with_structured_output(IntentStructure)


def understand_request(state: AgentState):

    prompt = f"""
    You are an intelligent calculator assistant responsible for understanding
    user requests and identifying their intent.

    User message:
    {state["user_message"]}

    Your task:
    1. Understand the user's message.
    2. Identify whether the user wants a mathematical calculation,
       general conversation, or clarification.
    3. If a calculation is requested, identify the correct arithmetic operation.
    4. Extract the two numbers involved in the calculation.
    5. Return exactly one intent from the available intents.
    6. Generate a helpful response when clarification or a general response is needed.

    Available intents:

    - addition_node:
      When the user wants to add two numbers.

    - subtraction_node:
      When the user wants to subtract one number from another.

    - multiplication_node:
      When the user wants to multiply two numbers.

    - division_node:
      When the user wants to divide one number by another.

    - number_error:
      When a calculation is requested but the user has not provided exactly
      two identifiable numbers.

    - clarification_required:
      When the user provides numbers but does not clearly specify
      which mathematical operation they want to perform.

    - general_query:
      When the user asks a general question, greets you, or starts
      a conversation unrelated to mathematical calculations.

    Important rules:

    - Support integers, decimal numbers, negative numbers, and numbers
      written as words.
    - Understand different ways of expressing the same mathematical operation.
    - Do not perform the calculation yourself.
    - Extract numbers in the correct mathematical order.
    - For example, "Subtract 10 from 50" means 50 - 10.
    - For example, "Divide 5 into 100" means 100 / 5.
    - Never assume addition just because two numbers are provided.
    - If the operation is unclear, select clarification_required.
    - If the request is unrelated to calculations, select general_query.
    - If a calculation is requested but the number of values is incorrect,
      select number_error.
    - Set num1 and num2 to None when they are unavailable or unnecessary.
    - Provide a meaningful and user-friendly response for general_query,
      clarification_required, and number_error.
    - For calculation intents, response can be None.
    """

    response = calculator_llm.invoke(prompt)

    return {
        "intent": response.intent,
        "num1": response.num1,
        "num2": response.num2,
        "response": response.response,
    }


def addition_node(state: AgentState):
    return {"response": state["num1"] + state["num2"]}


def subtraction_node(state: AgentState):
    num1 = state["num1"]
    num2 = state["num2"]

    result = num1 - num2

    return {"response": f"Subtraction result: {result}"}


def multiplication_node(state: AgentState):
    return {"response": state["num1"] * state["num2"]}


def division_node(state: AgentState):
    num1 = state["num1"]
    num2 = state["num2"]

    if num2 == 0:
        return {"response": "Cannot divide by zero. Please provide a non-zero divisor."}

    result = num1 / num2

    return {"response": f"Division result: {result}"}


def number_error(state: AgentState):
    message = state["user_message"].lower()

    numbers = re.findall(r"-?\d+(?:\.\d+)?", message)

    if len(numbers) == 0:
        response = "I couldn't identify any numbers. Please provide two numeric values."

    elif len(numbers) == 1:
        response = "Please provide two numbers to perform the calculation."

    else:
        response = "Please provide exactly two numbers to perform the calculation."

    return {"response": response}


def route_request(state: AgentState):
    return state["intent"]


def general_query(state: AgentState):
    return {"response": state["response"]}


def clarification_required(state: AgentState):
    return {"response": state["response"]}


builder.add_node("understand_request", understand_request)
builder.add_node("addition_node", addition_node)
builder.add_node("subtraction_node", subtraction_node)
builder.add_node("multiplication_node", multiplication_node)
builder.add_node("division_node", division_node)
builder.add_node("number_error", number_error)
builder.add_node("general_query", general_query)
builder.add_node("clarification_required", clarification_required)

builder.add_conditional_edges(
    "understand_request",
    route_request,
    {
        "addition_node": "addition_node",
        "subtraction_node": "subtraction_node",
        "multiplication_node": "multiplication_node",
        "division_node": "division_node",
        "number_error": "number_error",
        "clarification_required": "clarification_required",
        "general_query": "general_query",
    },
)

builder.add_edge(START, "understand_request")
builder.add_edge("addition_node", END)
builder.add_edge("subtraction_node", END)
builder.add_edge("multiplication_node", END)
builder.add_edge("division_node", END)
builder.add_edge("number_error", END)
builder.add_edge("general_query", END)
builder.add_edge("clarification_required", END)

graph = builder.compile()

result = graph.invoke({"user_message": "Divide 100 by 0"})

print("result", result)
