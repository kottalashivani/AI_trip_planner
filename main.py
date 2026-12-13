
import os
import streamlit as st
from dotenv import load_dotenv
from typing import TypedDict

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END


# =========================================================
# 1. STREAMLIT PAGE SETUP
# =========================================================

st.set_page_config(
    page_title="AI Trip Planner",
    page_icon="✈️",
    layout="wide"
)

st.title("✈️ AI Trip Planner")
st.write("Plan your trip with AI using LangGraph and Groq.")


# =========================================================
# 2. LOAD API KEY
# =========================================================

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    st.error("GROQ_API_KEY not found. Please add it to your .env file.")
    st.stop()


# =========================================================
# 3. CREATE LLM
# =========================================================

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.3,
    api_key=api_key
)


# =========================================================
# 4. DEFINE STATE
# =========================================================

class TripState(TypedDict):
    destination: str
    days: int
    budget: int
    interests: str

    understanding: str
    places: str
    food: str
    activities: str

    trip_plan: str
    budget_status: str
    attempts: int
    final_plan: str


# =========================================================
# 5. NODE 1 - UNDERSTAND TRIP
# =========================================================

def understand_trip(state: TripState):

    prompt = ChatPromptTemplate.from_template("""
    You are a helpful travel planner.

    Understand this trip request.

    Destination: {destination}
    Number of days: {days}
    Budget: {budget}
    Interests: {interests}

    Give a short summary of what the traveler wants.
    """)

    response = (prompt | llm).invoke({
        "destination": state["destination"],
        "days": state["days"],
        "budget": state["budget"],
        "interests": state["interests"]
    })

    return {"understanding": response.content}


# =========================================================
# 6. NODE 2 - SUGGEST PLACES
# =========================================================

def suggest_places(state: TripState):

    prompt = ChatPromptTemplate.from_template("""
    You are a travel expert.

    Suggest 4 to 6 tourist places.

    Destination: {destination}
    Days: {days}
    Interests: {interests}

    Keep the suggestions simple and realistic.
    """)

    response = (prompt | llm).invoke({
        "destination": state["destination"],
        "days": state["days"],
        "interests": state["interests"]
    })

    return {"places": response.content}


# =========================================================
# 7. NODE 3 - SUGGEST FOOD
# =========================================================

def suggest_food(state: TripState):

    prompt = ChatPromptTemplate.from_template("""
    You are a local food expert.

    Suggest affordable local food options.

    Destination: {destination}
    Budget: {budget}
    Interests: {interests}

    Keep the answer short.
    """)

    response = (prompt | llm).invoke({
        "destination": state["destination"],
        "budget": state["budget"],
        "interests": state["interests"]
    })

    return {"food": response.content}


# =========================================================
# 8. NODE 4 - SUGGEST ACTIVITIES
# =========================================================

def suggest_activities(state: TripState):

    prompt = ChatPromptTemplate.from_template("""
    You are a travel activity expert.

    Suggest simple and affordable activities.

    Destination: {destination}
    Days: {days}
    Interests: {interests}

    Keep the answer short.
    """)

    response = (prompt | llm).invoke({
        "destination": state["destination"],
        "days": state["days"],
        "interests": state["interests"]
    })

    return {"activities": response.content}


# =========================================================
# 9. NODE 5 - CREATE TRIP PLAN
# =========================================================

def create_trip_plan(state: TripState):

    prompt = ChatPromptTemplate.from_template("""
    You are an expert travel planner.

    Create a {days}-day travel itinerary.

    Destination: {destination}
    Budget: {budget}

    Places:
    {places}

    Food:
    {food}

    Activities:
    {activities}

    Create a simple day-by-day plan.
    Give an estimated total cost at the end.
    """)

    response = (prompt | llm).invoke({
        "destination": state["destination"],
        "days": state["days"],
        "budget": state["budget"],
        "places": state["places"],
        "food": state["food"],
        "activities": state["activities"]
    })

    return {"trip_plan": response.content}


# =========================================================
# 10. NODE 6 - CHECK BUDGET
# =========================================================

def check_budget(state: TripState):

    prompt = ChatPromptTemplate.from_template("""
    Check whether this travel plan fits the given budget.

    Budget: {budget}

    Trip Plan:
    {trip_plan}

    Respond with ONLY one of these:
    OK
    OVER
    """)

    response = (prompt | llm).invoke({
        "budget": state["budget"],
        "trip_plan": state["trip_plan"]
    })

    result = response.content.strip().upper()

    if result.startswith("OK"):
        status = "OK"
    else:
        status = "OVER"

    return {"budget_status": status}


# =========================================================
# 11. NODE 7 - BUDGET DECISION
# =========================================================

def budget_decision(state: TripState):

    if state["budget_status"] == "OK":
        return "final"

    if state["attempts"] >= 2:
        return "final"

    return "reduce_cost"


# =========================================================
# 12. NODE 8 - REDUCE COST
# =========================================================

def reduce_cost(state: TripState):

    prompt = ChatPromptTemplate.from_template("""
    The following travel plan is too expensive.

    Destination: {destination}
    Days: {days}
    Budget: {budget}

    Current Plan:
    {trip_plan}

    Reduce the cost.

    Keep important places and activities,
    but replace expensive options with affordable ones.

    Create a new complete travel plan.
    Give an estimated total cost at the end.
    """)

    response = (prompt | llm).invoke({
        "destination": state["destination"],
        "days": state["days"],
        "budget": state["budget"],
        "trip_plan": state["trip_plan"]
    })

    return {
        "trip_plan": response.content,
        "attempts": state["attempts"] + 1
    }


# =========================================================
# 13. NODE 9 - GENERATE FINAL PLAN
# =========================================================

def generate_final_plan(state: TripState):

    prompt = ChatPromptTemplate.from_template("""
    You are a professional travel planner.

    Create the final travel itinerary.

    Destination: {destination}
    Number of days: {days}
    Budget: {budget}

    Trip Plan:
    {trip_plan}

    Include:
    1. Day-by-day plan
    2. Places to visit
    3. Food suggestions
    4. Activities
    5. Estimated budget

    Keep the final answer clear and concise.
    """)

    response = (prompt | llm).invoke({
        "destination": state["destination"],
        "days": state["days"],
        "budget": state["budget"],
        "trip_plan": state["trip_plan"]
    })

    return {"final_plan": response.content}


# =========================================================
# 14. CREATE LANGGRAPH
# =========================================================

builder = StateGraph(TripState)

builder.add_node("understand", understand_trip)
builder.add_node("places", suggest_places)
builder.add_node("food", suggest_food)
builder.add_node("activities", suggest_activities)
builder.add_node("create_plan", create_trip_plan)
builder.add_node("check_budget", check_budget)
builder.add_node("reduce_cost", reduce_cost)
builder.add_node("final", generate_final_plan)


# =========================================================
# 15. ADD EDGES
# =========================================================

builder.add_edge(START, "understand")

# Parallel branches
builder.add_edge("understand", "places")
builder.add_edge("understand", "food")
builder.add_edge("understand", "activities")

# Wait for all three branches before creating the plan
builder.add_edge(
    ["places", "food", "activities"],
    "create_plan"
)

builder.add_edge("create_plan", "check_budget")

# Conditional budget decision
builder.add_conditional_edges(
    "check_budget",
    budget_decision,
    {
        "final": "final",
        "reduce_cost": "reduce_cost"
    }
)

# Budget adjustment loop
builder.add_edge("reduce_cost", "check_budget")

builder.add_edge("final", END)

graph = builder.compile()


# =========================================================
# 16. STREAMLIT USER INPUT
# =========================================================

st.subheader("🌍 Enter Your Trip Details")

with st.form("trip_form"):

    destination = st.text_input(
        "Destination",
        placeholder="Example: Hyderabad"
    )

    days = st.number_input(
        "Number of days",
        min_value=1,
        max_value=30,
        value=3
    )

    budget = st.number_input(
        "Total budget (₹)",
        min_value=1000,
        value=10000,
        step=1000
    )

    interests = st.multiselect(
        "Select your interests",
        [
            "Food",
            "Historical places",
            "Shopping",
            "Nature",
            "Adventure",
            "Beaches",
            "Culture"
        ],
        default=["Food", "Historical places", "Shopping"]
    )

    other_interests = st.text_input(
        "Other interests (optional)"
    )

    submitted = st.form_submit_button(
        "✨ Generate My Trip Plan"
    )


# =========================================================
# 17. RUN LANGGRAPH AND DISPLAY RESULTS
# =========================================================

if submitted:

    if not destination.strip():
        st.warning("Please enter your destination.")

    elif not interests and not other_interests.strip():
        st.warning("Please select or enter at least one interest.")

    else:

        selected_interests = ", ".join(interests)

        if other_interests.strip():
            selected_interests += ", " + other_interests.strip()

        initial_state = {
            "destination": destination,
            "days": int(days),
            "budget": int(budget),
            "interests": selected_interests,

            "understanding": "",
            "places": "",
            "food": "",
            "activities": "",

            "trip_plan": "",
            "budget_status": "",
            "attempts": 0,
            "final_plan": ""
        }

        try:
            with st.spinner("Planning your trip... Please wait."):

                result = graph.invoke(initial_state)

            st.success("Your trip plan is ready!")

            st.subheader("🧳 Your Final Trip Plan")
            st.markdown(result["final_plan"])

            st.divider()

            st.subheader("📌 Trip Suggestions")

            with st.expander("Trip Understanding"):
                st.write(result["understanding"])

            with st.expander("Tourist Places"):
                st.write(result["places"])

            with st.expander("Local Food"):
                st.write(result["food"])

            with st.expander("Activities"):
                st.write(result["activities"])

            with st.expander("Budget Check"):
                st.write("Budget status:", result["budget_status"])
                st.write("Cost adjustment attempts:", result["attempts"])

        except Exception as e:
            st.error("Something went wrong while generating your trip.")
            st.exception(e)
