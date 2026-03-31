import os
import json
import sys
import time
import threading
from datetime import datetime
from langchain_ollama import OllamaLLM
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

os.system('')
CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
BOLD = "\033[1m"
RESET = "\033[0m"

def save_important_info(text):
    keywords = ["email", "@", "business", "company", "phone", "contact", "নাম", "ইমেইল", "ঠিকানা"]
    if any(word in text.lower() for word in keywords):
        lead_file = "user_leads.json"
        new_entry = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "user_message": text
        }
        data = []
        if os.path.exists(lead_file):
            with open(lead_file, "r", encoding="utf-8") as f:
                try:
                    data = json.load(f)
                except json.JSONDecodeError:
                    data = []
        data.append(new_entry)
        with open(lead_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
        return True
    return False

def loading_animation(stop_event):
    frames = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
    idx = 0
    while not stop_event.is_set():
        spinner = frames[idx % len(frames)]
        dots = "." * (idx % 4)
    
        sys.stdout.write(f"\r{BOLD}{CYAN}{spinner} BRAVIANT_AI IS PROCESSING{dots}   {RESET}")
        sys.stdout.flush()
        idx += 1
        time.sleep(0.1)
    
    sys.stdout.write("\r" + " " * 50 + "\r")
    sys.stdout.flush()

if not os.path.exists("database.txt"):
    with open("database.txt", "w", encoding="utf-8") as f:
        f.write("Braviant Agency helps businesses maximize profit using AI automation and RAG systems.")


loader = TextLoader("database.txt")
documents = loader.load()
text_splitter = CharacterTextSplitter(chunk_size=400, chunk_overlap=50)
docs = text_splitter.split_documents(documents)

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma.from_documents(documents=docs, embedding=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

template = """You are a highly professional AI Consultant for 'Braviant Agency'.
Your task is to provide technical and business insights based on the context below.
If you don't know the answer, politely ask the user for their email or business details.

Context: {context}
Question: {question}

Answer:"""

prompt = ChatPromptTemplate.from_template(template)
llm = OllamaLLM(model="qwen2.5:0.5b")

rag_chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)


print("\n" + "="*50)
print(f"{GREEN}{BOLD}🚀 BRAVIANT AI AGENCY CORE INITIALIZED{RESET}")
print(f"{CYAN}AI Solutions to maximize your business benefit.{RESET}")
print("="*50)

while True:
    try:
        user_input = input(f"\n{BOLD}{GREEN}USER@BRAVIANT > {RESET}")
        
        if user_input.lower() in ['exit', 'quit', 'বন্ধ']:
            print(f"\n{YELLOW}System shutting down... Goodbye!{RESET}")
            break

        if not user_input.strip():
            continue

        if save_important_info(user_input):
            print(f"{YELLOW}[SYSTEM]: Important lead captured locally.{RESET}")

        stop_loading = threading.Event()
        loader_thread = threading.Thread(target=loading_animation, args=(stop_loading,))
        loader_thread.start()


        response = rag_chain.invoke(user_input)
        
        stop_loading.set()
        loader_thread.join()

        print(f"\n{BOLD}{CYAN}BRAVIANT_AI_RESPONSE:{RESET}")
        print(f"{response}\n")
        print(f"{GREEN}---{RESET}")

    except KeyboardInterrupt:
        print(f"\n{RED}Interrupted by user. Exiting...{RESET}")
        break
    except Exception as e:
        if 'stop_loading' in locals():
            stop_loading.set()
        print(f"\n{RED}[ERROR]: {e}{RESET}")