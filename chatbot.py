import os
from dotenv import load_dotenv
from poml.integration.langchain import LangChainPomlTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage


load_dotenv()
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0.7)
conversation_history = []

def chatbot(user_input, history=None):
    global conversation_history

    if history is None:
        history = conversation_history
    prompt = LangChainPomlTemplate.from_file("prompt.poml")
    history_text = "\n".join([f"Human: {h['user']}\nAssistant: {h['bot']}" for h in conversation_history[-5:]])
    context={"question":user_input,"history":history_text}
    chain = prompt | llm | StrOutputParser()
    response = chain.invoke({"user_input": user_input, "chat_history": history})
    history.append({"role": "user", "content": user_input})
    history.append({"role": "assistant", "content": response})
    if len(history)>10:
        history.pop(0)
        return response
if __name__ == "__main__":
    print("Welcome to the chatbot! Type 'quit' to exit.")
    
    while True:
        user_message = input("You: ")
        if user_message.lower() == 'quit':
            break
        
        bot_response = chatbot(user_message)
        print(f"Bot: {bot_response}")
