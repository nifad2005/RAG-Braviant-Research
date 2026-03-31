import json
import os
import pandas as pd
from tabulate import tabulate
from langchain_ollama import OllamaLLM

llm = OllamaLLM(model="qwen2.5:0.5b")
def extract_important_info(text):
    prompt = f"""Extract only the most important business info (Name, Email, or Service needed) from this text in 5-10 words. 
    If no specific info, say 'General Query'.
    Text: {text}
    Info:"""
    try:
        response = llm.invoke(prompt)
        return response.strip()
    except:

        return "Error in AI"

def analyze_leads():
    file_path = "user_leads.json"
    
    if not os.path.exists(file_path) or os.stat(file_path).st_size == 0:
        print("কোনো ডাটা পাওয়া যায়নি।")
        return

    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    df = pd.DataFrame(data)

    print("\nAI analyzing messages... please wait...")
    df['Important Info'] = df['user_message'].apply(extract_important_info)

    display_df = df[['timestamp', 'Important Info', 'user_message']]
    
    print("\n" + "="*80)
    print("Braviant Agency - AI Lead Analysis")
    print("="*80)
    print(tabulate(display_df, headers=['Time', 'AI Summary', 'Full Message'], tablefmt='psql', showindex=False))

if __name__ == "__main__":
    analyze_leads()