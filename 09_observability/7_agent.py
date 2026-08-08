from langchain_ollama import ChatOllama
from langchain_core.tools import tool
import requests
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_classic.agents.tool_calling_agent.base import create_tool_calling_agent
from langchain_classic.agents.agent import AgentExecutor
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from dotenv import load_dotenv

from langfuse import get_client, observe
from langfuse.langchain import CallbackHandler

load_dotenv()

# ************************** Observability *******************************
# Initialise langfuse clinet
langfuse = get_client()

# Initialiase langfuse CallbackHandler for langchain (tracing)
langfuse_handler = CallbackHandler()
# ***********************************************************************

search_tool = DuckDuckGoSearchRun()

@tool
@observe(name='get_weather_data', as_type='tool')
def get_weather_data(city: str) -> str:
    """
    Fetches current weather data for a given city using the Open-Meteo API.

    This function performs the following steps:
    1. Calls the Open-Meteo Geocoding API to convert the city name into latitude and longitude.
    2. Uses the obtained coordinates to fetch current weather data from the Open-Meteo Forecast API.

    Args:
        city (str): Name of the city for which weather data is required.

    Returns:
        str: JSON response containing current weather details such as temperature,
             wind speed, wind direction, and timestamp.
    """
    # Step 1: Get coordinates
    geocode_url = f"https://geocoding-api.open-meteo.com/v1/search?name={city}"
    geo_response = requests.get(geocode_url).json()
    lat = geo_response['results'][0]['latitude']
    lon = geo_response['results'][0]['longitude']

    # Step 2: Get current weather
    weather_url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "current_weather": True
    }
    weather_response = requests.get(weather_url, params=params).json()
    return weather_response

llm = ChatOllama(model="qwen3.5:4b")

# Step 2: Pull the ReAct prompt from LangChain Hub
prompt = ChatPromptTemplate.from_messages([
    ("system", 
     "You are a helpful assistant. "
     "You can use tools to answer questions. "
     "Use the appropriate tool when needed. "
     "If multiple steps are required, complete them step by step."
    ),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad")
])

# Step 3: Create the ReAct agent manually with the pulled prompt
tools=[search_tool, get_weather_data]

agent = create_tool_calling_agent(llm, tools, prompt)

# Step 4: Wrap it with AgentExecutor
executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    handle_parsing_errors=True,
    max_iterations=3   # reduce looping
)

# What is the release date of Dhadak 2?
# What is the current temp of gurgaon
# Identify the birthplace city of Kalpana Chawla (search) and give its current temperature.

# Step 5: Invoke
config = {
    "callbacks": [langfuse_handler]
}
response = executor.invoke({"input": "Identify the birthplace city of Kalpana Chawla (search) and give its current temperature."}, config=config)
print(response)

print(response['output'])