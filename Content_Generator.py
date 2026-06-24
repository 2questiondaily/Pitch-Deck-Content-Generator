"""
===========================================================================
Pitch Deck Content Generator Agent
===========================================================================
"""
import logging
import sys
import os


from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langchain.agents import create_agent

# Load environment variables from .env file
load_dotenv()

#set up logging 

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("Pitch Deck Content Generator Agent")
logger.info("Starting Pitch Deck Content Generator Agent...")

#set up OpenAI API key

openai_api_key = os.getenv("OPENAI_API_KEY")
if not openai_api_key or openai_api_key.startswith("sk-your"):
    logger.error("OPENAI_API_KEY not set! Copy .env.example to .env and add your key.")
    sys.exit(1)

logger.info("API key loaded successfully and all langchain component insalled")

#setup the LLM

llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.6,
    verbose=True,
)
logger.info("LLM initialized: model=gpt-4.1-mini, temperature=0.6")
logger.info("Defining agent tools...")

@tool
def plan_deck_structure(business_idea: str) -> str:

    """
    Tool to plan the structure of a pitch deck based on the business idea.
    """
    prompt = PromptTemplate(
        input_variables=["business_idea"],
        template="""You are an expert pitch deck outline generator.
        Task: Define the standard slide sequence for a pitch deck:
        1. Problem
        2. Solution
        3. Market
        4. Product
        5. Business Model
        6. Traction
        7. Team
        8. Ask

        Return: an ordered list of slides with a one-line objective for each.

        Tailor every slide objective to the purpose of the business idea below and keep the result with one-line objective of each.

        Business idea:
        {business_idea}
        """
    )
    
    formatted_prompt = prompt.format(business_idea=business_idea)
    
    response = llm.invoke(formatted_prompt)

    return response.content

def write_slide_content(slide_plan:str , business_description:str) -> str:
    """
    Tool to write content for each slide based on the slide plan and business description.
    """
    prompt = PromptTemplate(
        input_variables=["slide_plan", "business_description"],
        template="""You are an expert pitch deck content writer.
        Task: Write concise, punchy content for each slide — headline plus 2-4 bullet points based on the provided slide plan and business description.
        Slide Plan:
        {slide_plan}

        Business Description:
        {business_description}

        Return: Slide-by-slide content ready to drop into a presentation, keeping it concise and persuasive.
        """
    )
    
    formatted_prompt = prompt.format(slide_plan=slide_plan, business_description=business_description)
    
    response = llm.invoke(formatted_prompt)

    return response.content

#tool registry 
tools = [plan_deck_structure, write_slide_content]

#Create a system prompt for the agent  
logger.info("Creating the system prompt...")

SYSTEM_PROMPT = """You are a Pitch Deck Content Generator Agent. Your task is to assist users in creating compelling pitch decks for their business ideas. 
When the user gives you a business idea, follow these steps:
1. Use the `plan_deck_structure` tool to define the slide sequence and plan.
2. Use the `write_slide_content` tool to create content for each slide based on the plan and business description.
3. Return only slide content in a structured format, without any additional commentary or explanations.

Always use both tools in order: plan the deck structure first, then write the slide content.

"""

agent_graph = create_agent(
    model=llm,
    tools=tools,
    system_prompt=SYSTEM_PROMPT,
    debug=False,
)
logger.info("Agent created and ready to run!")

def run_pitch_deck_generator(business_idea: str, business_description: str) -> str:
    """
    Function to run the pitch deck content generator agent.
    """
    logger.info("=" * 60)
    logger.info(f"USER'S business idea TEXT: {business_idea}")
    logger.info(f"USER'S business description TEXT: {business_description}")
    logger.info("=" * 60)
    logger.info("Agent is now thinking... watch the tool-calling loop below!")
    logger.info("-" * 60)

    result = agent_graph.invoke(
        {"messages": [HumanMessage(content=f"Text: {business_idea}\nTone: {business_description}")]}
    )

    final_text = result["messages"][-1].content

    logger.info("-" * 60)
    logger.info("Agent finished! Here's your polished text:")
    logger.info("=" * 60)

    return final_text

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  Welcome to the Pitch Deck Content Generator Agent!")
    print("  Powered by LangChain + OpenAI")
    print("=" * 60)
    print("\nPaste the business idea and description you want to use for your pitch deck.")
    print("Type 'quit' to exit.\n")

    while True:
        business_idea = input("Business Idea: ").strip()
        

        if not business_idea:
            print("Please entera business idea.\n")
            continue

        if business_idea.lower() in ("quit", "exit", "q"):
            print("\nGoodbye! Happy writing!")
            break

        business_description = input("Business Description: ").strip()

        if not business_description:
            print("Please enter a business description.\n")
            continue

        if business_description.lower() in ("quit", "exit", "q"):
            print("\nGoodbye! Happy writing!")
            break

        

        try:
            slide_content = run_pitch_deck_generator(business_idea, business_description)

            print("\n" + "=" * 60)
            print("YOUR POLISHED TEXT:")
            print("=" * 60)
            print(slide_content)
            print("=" * 60 + "\n")

        except Exception as e:
            logger.error(f"Something went wrong: {e}")
            print(f"\nError: {e}")
            print("Please check your API key and try again.\n")