from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
load_dotenv()


def main():

    information = """
    Elon Reeve Musk is a businessman and entrepreneur associated with
    companies including Tesla, SpaceX, Neuralink, and X.

    He co-founded Zip2 and X.com, which later became part of PayPal.
    He founded SpaceX in 2002 and became CEO of Tesla in 2008.
    He also co-founded OpenAI and later founded xAI.
    """

    summary_template = """
    Given the following information about a person:

    {information}

    Create:

    1. A short summary
    2. Two interesting facts about them
    """

    # Create Prompt Template
    summary_prompt_template = PromptTemplate(
        input_variables=["information"],
        template=summary_template
    )

    # Create Gemini LLM
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.6-flash"
    )
    # llm = ChatOllama(
    #     model="gemma3:270m"
    # )
    # Create Output Parser
    parser = StrOutputParser()

    # LCEL Chain
    chain = summary_prompt_template | llm | parser

    # Execute Chain
    response = chain.invoke({
        "information": information
    })

    print("\n--- Response ---")
    print(response)


if __name__ == "__main__":
    main()