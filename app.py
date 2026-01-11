from typing import Dict, TypedDict, List
from langchain.messages import AIMessage, HumanMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import StateGraph, END
from langchain_community.document_loaders import UnstructuredWordDocumentLoader
from langchain_community.vectorstores import FAISS
from langchain_aws import BedrockEmbeddings, ChatBedrock
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains.retrieval_qa.base import RetrievalQA
import boto3
import glob
import os
from dotenv import load_dotenv

load_dotenv()
# main application entry point
class TheoryOfChangeState(TypedDict):
    # current user input data
    is_approved: bool
    user_input: str
    user_agent_response: str

    # init documents context
    documents: list
    vectorstore: object

    # conversation history context
    conversation_history: List[Dict[str,str]]
    chat_messages: List[AIMessage | HumanMessage]
    all_business_details: str

    # metadata
    iteration_count: int

def _load_word_documents(directory: str, mode: str = "elements"):
    documents = []

    word_files = []
    # get all files in a directory that do not have the ~$ prefix
    word_files.extend(glob.glob(os.path.join(directory, "**/*.doc"), recursive=True))
    word_files.extend(glob.glob(os.path.join(directory, "**/*.docx"), recursive=True))
    word_files = [f for f in word_files if not os.path.basename(f).startswith("~$")]

    print(f"found {len(word_files)} word files")

    for file_path in word_files:
        loader = UnstructuredWordDocumentLoader(file_path=file_path, mode=mode)
        document = loader.load()
        documents.extend(document)

    return documents

def load_documents(state: TheoryOfChangeState):
    # get documents directory
    documents = _load_word_documents(os.getenv("DOCUMENTS_PATH","./documents"))

    # split the data into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    splits = text_splitter.split_documents(documents=documents)

    # embed the data into a vector store
    embeddings = BedrockEmbeddings(
        client=_get_bedrock_client(),
        model_id="amazon.titan-embed-text-v1",
        region_name=os.getenv("AWS_DEFAULT_REGION","us-east-1")
    )
    vectorstore = FAISS.from_documents(splits,embeddings)

    # update the state in the "documents" and "vectorstore" and then return it
    return {
        **state,
        "documents": splits,
        "vectorstore": vectorstore,
        "is_approved": False,
        "user_input": "",
        "user_agent_response": "",
        "conversation_history": [],
        "chat_messages": [],
        "all_business_details": "",
        "iteration_count": 0
    }

def get_user_input(state: TheoryOfChangeState):
    if int(state["iteration_count"]) > 0:
        print("please provide additional details or clearify your requirements:")

    user_input = input("your business details: ").strip()

    if state.get("all_business_details"):
        accumulated_details = f"{state["all_business_details"]}\n\n [Iteration {state['iteration_count'] + 1}]: {user_input}"
    else:
        accumulated_details = f"[Iteration 1]: {user_input}"
    
    chat_massages = state.get("chat_messages", []).copy()
    chat_massages.append(HumanMessage(content=user_input))

    return {
        **state,
        "all_business_details": accumulated_details,
        "user_input": user_input,
        "chat_messages": chat_massages
    }

def agent_process(state: TheoryOfChangeState):
    conversation_context = ""
    if state["conversation_history"]:
        conversation_context = "\n previous conversations:"
        for index, conversation in enumerate(state["conversation_history"],1):
            conversation_context += f"\n round: {index}"
            conversation_context += f"\n user: {conversation["user_input"]}"
            conversation_context += f"\n assistant: {conversation["agent_response"]}"
            conversation_context += f"\n user was {"satisfied" if conversation["satisfied"] else "not satisfied"}"

    llm = ChatBedrock(
        client=_get_bedrock_client(),
        region_name=os.getenv("AWS_REGION","us-east-1"),
        model_id=os.getenv("AWS_MODEL_ID","amazon.titan-text-premier-v1:0"),
        model_kwargs= {
            "temperature": float(os.getenv("TEMPERATURE", 0.7)),
            "top_p": 0.9,
            "max_tokens": int(os.getenv("MAX_TOKENS",2000))
        }
    )

    retriever = state["vectorstore"].as_retriever(search_kwargs={"k": 5})
    relevant_docs = retriever.invoke(state["user_input"])

    context = "\n\n".join([doc.page_content for doc in relevant_docs])
    
    full_prompt = f"""You are a Theory of Change specialist that helps organizations articulate their logic models.
Use the following context from the documentation to provide accurate and relevant information.

Context from documentation:
{context}

All previous data provided:
{state["all_business_details"]}

{conversation_context}

Current question:
{state["user_input"]}

IMPORTANT: 
- The generic theory of change description in your knowledge base is for reference only.
- You must base all work on user-provided materials.
- Always respond in the same language the user is using.
- Consider the entire conversation history above. If the user was not satisfied before, address their concerns and provide additional information or clarification.

Response:"""
    
    response = llm.invoke(full_prompt)
    agent_response = response.content
    print(f'\n{agent_response}')
    chat_messages = state["chat_messages"].copy()
    chat_messages.append(AIMessage(content=agent_response))

    return {
        **state,
        "user_agent_response": agent_response,
        "chat_messages": chat_messages
    }

def check_satisfaction(state: TheoryOfChangeState)->TheoryOfChangeState:
    satisfaction = input("\nAre you satisfied with the response? answer yes/no\n").strip().lower()
    is_satisfied = satisfaction in ["yes","y"]

    conversation_history = state.get("conversation_history",[]).copy()
    conversation_history.append({
        "iteration":state["iteration_count"] + 1,
        "user_input":state["user_input"],
        "agent_response":state["user_agent_response"],
        "satisfied":is_satisfied 
    })

    return {
        **state,
        "is_approved":is_satisfied,
        "conversation_history":conversation_history,
        "iteration_count":state["iteration_count"]+1
    }

def route_after_check_satisfaction(state: TheoryOfChangeState)->str:
    if state["is_approved"]:
        return "next_step"
    else:
        return "get_more_details"

def next_step(state: TheoryOfChangeState)->TheoryOfChangeState:
    print("next step required!")
    return state

def create_workflow():
    workflow = StateGraph(TheoryOfChangeState)

    workflow.add_node("load_documents",load_documents)
    workflow.add_node("get_user_input",get_user_input)
    workflow.add_node("agent_process",agent_process)
    workflow.add_node("check_satisfaction",check_satisfaction)
    workflow.add_node("next_step",next_step)

    workflow.add_edge("load_documents","get_user_input")
    workflow.add_edge("get_user_input","agent_process")
    workflow.add_edge("agent_process","check_satisfaction")

    workflow.add_conditional_edges(
        "check_satisfaction",
        route_after_check_satisfaction,
        {
            "next_step": "next_step",
            "get_more_details": "get_user_input"
        })

    workflow.set_entry_point("load_documents")
    workflow.add_edge("next_step", END)
    return workflow.compile()

def _get_bedrock_client():
    return boto3.client(
        service_name="bedrock-runtime",
        region_name=os.getenv("AWS_DEFAULT_REGION","us-east-1"),
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY")
    )

def main():
    # set the agent flow structure
    app=create_workflow()

    initial_state={
        "documents":[],
        "vectorstore":None,
        "user_input":"",
        "user_agent_response":"",
        "conversation_history":[],
        "chat_messages":[],
        "all_business_details":"",
        "iteration_count":0,
        "is_approved": False
    }
    app.invoke(initial_state)

if __name__ == "__main__":
    main()