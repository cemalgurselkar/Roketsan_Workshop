import os
from dotenv import load_dotenv
from langchain.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from rag import retriever, chain as rag_chain

load_dotenv()

general_model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
general_prompt = ChatPromptTemplate.from_messages([("system", """Sen genel sorulara cevap veren bir asistansın.
                    Kullanıcıdan gelen sorulara genel bilgiler üzerinden cevap veriyorsun.
                    Eğer sorunun cevabını genel bilgilerde bulamazsan, "Üzgünüm, bu sorunun cevabını genel bilgilerde bulamadım." şeklinde cevap veriyorsun."""),
        ("human", """Soru: {question}""")])

general_chain = general_prompt | general_model | StrOutputParser()

@tool
def general_question_tool(question: str) -> str:
    """Kullanıcıdan gelen genel sorulara cevap verir."""
    response = general_chain.invoke({"question": question})
    return response

@tool
def mil_std_rag_tool(question: str) -> str:
    """Kullanıcıdan gelen teknik sorulara cevap verir."""
    documents = retriever.invoke(question)
    context = "\n\n".join([doc.page_content for doc in documents])
    response = rag_chain.invoke({"context": context, "question": question})
    return response