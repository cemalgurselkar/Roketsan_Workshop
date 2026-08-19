import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

google_api = os.getenv("GOOGLE_API_KEY")

if not google_api:
    print("API KEY is not found!")
print("API is found!!")

model = ChatGoogleGenerativeAI(
    model = "gemini-3.5-flash-lite",
)

prompts = ChatPromptTemplate.from_messages(
    [
        SystemMessage(content="Sen teknik konuları anlatan bir eğitim asistanısın."),
        HumanMessage(content="{user_prompt}"),
    ]
)

message = prompts.format_messages(user_prompt="Python programlama dilini anlatır mısın?")

response = model.invoke(input=message)

print(response.content)