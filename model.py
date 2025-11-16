from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_community.llms import CTransformers
import chainlit as cl
import os

DB_FAISS_PATH = 'vectorstore/db_faiss'

# Medical-focused prompt for better answers
custom_prompt_template = """You are a medical assistant. Use the following medical information to answer the question accurately and professionally.

Context from medical encyclopedia:
{context}

Question: {question}

Provide a clear, concise medical answer based on the context above. If you're unsure, say so.

Answer:"""

def format_docs(docs):
    """Format documents for context"""
    return "\n\n".join(doc.page_content[:500] for doc in docs)

def load_llm():
    """Load a working LLM with proper configuration"""
    try:
        print("Loading Llama-2 medical model...")
        
        llm = CTransformers(
            model="TheBloke/Llama-2-7B-Chat-GGML",
            model_type="llama",
            config={
                'max_new_tokens': 256,
                'temperature': 0.7,
                'context_length': 2048,
                'threads': 4,
                'batch_size': 512,
            }
        )
        
        print("Llama-2 model loaded successfully")
        return llm
        
    except Exception as e:
        print(f"Error loading Llama model: {e}")
        print("Trying alternative approach...")
        return None

def create_qa_system():
    """Create the QA system with retriever and LLM"""
    print("Loading medical knowledge base...")
    
    # Load embeddings and vector store
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )
    
    db = FAISS.load_local(DB_FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
    retriever = db.as_retriever(search_kwargs={'k': 3})
    
    print("Medical knowledge base loaded")
    
    # Load LLM
    llm = load_llm()
    
    if llm is None:
        print("LLM not available, using retrieval-only mode")
        return None, retriever
    
    # Create prompt template
    prompt = PromptTemplate(
        template=custom_prompt_template,
        input_variables=['context', 'question']
    )
    
    # Create the chain with LCEL
    qa_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return qa_chain, retriever

# Global variables
global_chain = None
global_retriever = None
is_initialized = False

@cl.on_chat_start
async def start():
    global global_chain, global_retriever, is_initialized
    
    msg = cl.Message(content="Initializing Medical AI Assistant...")
    await msg.send()
    
    try:
        if not is_initialized:
            chain, retriever = create_qa_system()
            global_chain = chain
            global_retriever = retriever
            is_initialized = True
        
        if global_chain is not None:
            msg.content = "Medical AI Assistant Ready!\n\nI can answer your medical questions using the Gale Encyclopedia of Medicine.\n\nAsk me anything about diseases, symptoms, treatments, etc."
        else:
            msg.content = "Running in basic mode. I can search medical information but won't generate custom responses."
        
        await msg.update()
        
    except Exception as e:
        print(f"Initialization error: {e}")
        msg.content = "Error starting the bot. Please check the logs and restart."
        await msg.update()

@cl.on_message
async def main(message: cl.Message):
    global global_chain, global_retriever
    
    if global_retriever is None:
        await cl.Message(content="System not initialized. Please restart the bot.").send()
        return
    
    try:
        # Show processing indicator
        processing_msg = cl.Message(content="Searching medical database...")
        await processing_msg.send()
        
        if global_chain is not None:
            # Use the full AI chain for intelligent responses
            processing_msg.content = "Generating intelligent response..."
            await processing_msg.update()
            
            # Generate AI response
            answer = await cl.make_async(global_chain.invoke)(message.content)
            
        else:
            # Fallback: Use retrieval only
            processing_msg.content = "Extracting information..."
            await processing_msg.update()
            
            docs = global_retriever.invoke(message.content)
            if docs:
                answer = f"Based on the medical encyclopedia:\n\n{docs[0].page_content[:400]}..."
            else:
                answer = "I couldn't find relevant information in the medical database."
        
        # Remove processing message
        await processing_msg.remove()
        
        # Add sources
        docs = global_retriever.invoke(message.content)
        if docs:
            sources_text = "\n\n---\n**Sources:**\n"
            for i, doc in enumerate(docs[:2], 1):
                page = doc.metadata.get('page', 'N/A')
                source = os.path.basename(doc.metadata.get('source', 'Unknown'))
                sources_text += f"{i}. {source}, Page {page}\n"
            answer += sources_text
        
        # Send the answer
        await cl.Message(content=answer).send()
        
    except Exception as e:
        print(f"Error processing question: {e}")
        await processing_msg.remove()
        await cl.Message(content="Error generating response. The question might be too complex. Please try rephrasing or asking something simpler.").send()

