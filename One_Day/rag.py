import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings, GoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

embedding = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

vector_store = FAISS.load_local("faiss_index",
         embeddings=embedding,
         allow_dangerous_deserialization=True)

# Retriever

retriever = vector_store.as_retriever(search_kwargs={"k": 3}, search_type="similarity")

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", """Sen teknik döküman sorularını cevaplayan bir asistansın.
                    Kullanıcıdan gelen sorulara teknik dökümanlar üzerinden cevap veriyorsun.
                    Eğer sorunun cevabını teknik dökümanlarda bulamazsan, "Üzgünüm, bu sorunun cevabını teknik dökümanlarda bulamadım." şeklinde cevap veriyorsun."""),

        ("human", 
        """Context: {context}
            Soru: {question}"""),
    ])

output_parser = StrOutputParser()
chain = prompt | model | output_parser

question = "Elektronik kontrol biriminin maksimum çalışma sıcaklığı nedir?"
documents = retriever.invoke(question)
context = "\n\n".join([doc.page_content for doc in documents])

response = chain.invoke({"context": context, "question": question})

print(response)