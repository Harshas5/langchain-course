from dotenv import load_dotenv

load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch





llm = ChatGoogleGenerativeAI(
   model="gemini-3.6-flash"
)
tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools)


def main():
    result = agent.invoke({"messages": HumanMessage(content="Want to search the job opening in the linked posted within a week with 3 years of experiance based on bengaluru in a list")})
    print(result)
if __name__=="__main__":
    main()