from typing import TypedDict

from langgraph.graph import END, START, StateGraph


class AgentState(TypedDict):
    user_message: str
    intent: str
    response: str


builder = StateGraph(AgentState)


def understand_request(state: AgentState):
    message = state["user_message"]

    if "add" in message.lower():
        return {"intent": "addition_node"}
    if "substract" in message.lower():
        return {"intent": "substraction_node"}
    if "multiply" in message.lower():
        return {"intent": "multiplication_node"}
    if "divide" in message.lower():
        return {"intent": "division_node"}
    else:
        return {"intent": "genral_query"}


def addition_node(state: AgentState):
    return {"response": "Addition workflow begins"}


def substraction_node(state: AgentState):
    return {"response": "Substraction workflow begins"}


def multiplication_node(state: AgentState):
    return {"response": "Multiplication workflow begins"}


def division_node(state: AgentState):
    return {"response": "Division workflow begins"}


def genral_query(state: AgentState):
    return {"response": "Genral query workflow begins"}


def route_request(state: AgentState):
    return state["intent"]


builder.add_node("understand_request", understand_request)
builder.add_node("addition_node", addition_node)
builder.add_node("substraction_node", substraction_node)
builder.add_node("multiplication_node", multiplication_node)
builder.add_node("division_node", division_node)
builder.add_node("genral_query", genral_query)

builder.add_conditional_edges(
    "understand_request",
    route_request,
    {
        "addition_node": "addition_node",
        "substraction_node": "substraction_node",
        "multiplication_node": "multiplication_node",
        "division_node": "division_node",
        "genral_query": "genral_query",
    },
)

builder.add_edge(START, "understand_request")
builder.add_edge("addition_node", END)
builder.add_edge("substraction_node", END)
builder.add_edge("multiplication_node", END)
builder.add_edge("division_node", END)
builder.add_edge("genral_query", END)

graph = builder.compile()

result = graph.invoke({"user_message": "I want to create a reminder add"})

print("result", result)
