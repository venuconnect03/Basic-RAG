from langchain_community.document_loaders import TextLoader

loader = TextLoader("Document.txt", encoding="utf-8")
documents = loader.load()

from langchain_text_splitters import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=30
)

chunks = text_splitter.split_documents(documents)

from langchain_huggingface import HuggingFaceEmbeddings

embedding = HuggingFaceEmbeddings(
    model="sentence-transformers/all-MiniLM-L6-v2",
)

from langchain_community.vectorstores import Chroma

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embedding
)

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 2}
)

from langchain_google_genai import GoogleGenerativeAI

llm = GoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0
)

from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_template("""
Answer the question using only the following context.

If the answer is not available in context, say:
'I don't have enough information to answer that question.'

context:
{context}

question:
{question}

Answer:
""")

from langchain_core.output_parsers import StrOutputParser

def rag_answer(question):

    retrieved_docs = retriever.invoke(question)

    context = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    chain = prompt | llm | StrOutputParser()

    answer = chain.invoke({
        "context": context,
        "question": question
    })

    print("\nRetrieved information:")

    for doc in retrieved_docs:
        print("-", doc.page_content)

        print("\nAnswer:")
        print(answer)

while True:

    question = input("Ask a question (type exit to stop): ")

    if question.lower() == "exit":
        break

    rag_answer(question)