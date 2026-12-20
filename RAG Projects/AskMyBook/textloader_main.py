from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_community.document_loaders import TextLoader
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

data = TextLoader("documentloaders/notes.txt")
docs = data.load()

template = ChatPromptTemplate.from_messages(
    [("system", "you are a AI that summarizes the text"),
     ("human", "{data}")]
)

model = init_chat_model("google_genai:gemini-3.8-flash")

prompt = template.format_messages(data=docs[0].page_content)

result = model.invoke(prompt)

print(result.text)
