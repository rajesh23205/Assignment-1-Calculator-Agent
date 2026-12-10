from typing import TypedDict

from langgraph.graph import END, START, StateGraph


class AgentState(TypedDict):
    user_mesage: str
    intent: str
    response: str


builder = StateGraph(AgentState)


def understand_request(state: AgentState):
    return {"intent": "schedule_meeting"}


def schedule_meeting():
    print("meeting schedule workflow begins")


builder.add_node("understand_request", understand_request)
builder.add_node("schedule_meeting", schedule_meeting)

builder.add_edge(START, "understand_request")
builder.add_edge("schedule_meeting", END)

graph = builder.compile()

result = graph.invoke({"user_mesage": "I want to create a reminder"})

print("result", result)
