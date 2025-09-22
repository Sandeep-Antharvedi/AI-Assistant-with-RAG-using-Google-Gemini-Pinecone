import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
import os
from google import genai
from pinecone import Pinecone, ServerlessSpec

# Set API key before creating client
os.environ["GOOGLE_API_KEY"] = "AIzaSyC-OE4f6d2X-d_bqm3E10xxdRaKfimekm0"
client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash")
# Initialize Pinecone
pinecone_environment = ServerlessSpec(cloud='aws', region='us-east-1')
pc = Pinecone(api_key="pcsk_3uD6Rz_HacbJsfK6n1Rj7zjdFi3oVX8LXx7TE86SJm6CF1DBYJD3hFsZroEnYD8p5TtmC6", environment=pinecone_environment)
index_name = "developer-quickstart-py"

# Function to create embeddings using Google Gemini model
def create_gemini_text_embeddings(text):
    try:
        result = client.models.embed_content(
            model="models/text-embedding-004",
            contents=text)
        embeddings = result.embeddings[0].values
        print("embeddings from the create func ()", len(embeddings))
        return embeddings
    except Exception as e:
        print(f"Error creating embeddings: {str(e)}")
        return []

# Function to upsert embeddings to Pinecone
def upsert_to_pinecone(index_name, id, vector):
    try:
        index = pc.Index(index_name)
        index.upsert([(id, vector)])
        print("upserted successfully")
    except Exception as e:
        print(f"Error upserting to Pinecone: {str(e)}")

# Function to format the context for response
def format_context(context_str):
    prompt = f"""
    Context:
    {context_str}
    
    """
    return prompt

# Function to search for similar content in Pinecone
def search_similar_content(query):
    query_embeddings = create_gemini_text_embeddings(query)
    print("inside search func")

    if not query_embeddings:
        print("Failed to generate embeddings for the query.")
        return "Unable to generate embeddings for the query."

    index = pc.Index(index_name)
    try:
        results = index.query(vector=query_embeddings, top_k=2, namespace='train_data', include_metadata=True)
    except Exception as e:
        print(f"Error during Pinecone query: {str(e)}")
        return "No results found."

    if results and results.matches:
        similar_content = []
        for match in results.matches:
            similarity_score = match['score']
            if similarity_score > 0.3:
                if match.metadata and 'output' in match.metadata:
                    similar_content.append(match.metadata['output'])
                else:
                    similar_content.append("[No output metadata found]")
            else:
                return format_context(" model please provide your answer if possible in one word or one sentence or pararaph or any other format if neccesarry.And also dont specify about this context")
        
        context_str = "\n".join(similar_content)
        bla = " model please provide your answer if possible in one word or one sentence or pararaph or any other format if neccesarry.And also dont specify about this context"
        return format_context(context_str + bla)
    else:
        print("No matches found in Pinecone.")
        return "No results found."

# Function to generate a response using Gemini model
def generate_response_with_gemini(query, similar_content):
    return ask_question_with_context(query, similar_content)

# Function to ask a question with additional context
def ask_question_with_context(query, similar_content):
    prompt = f"User query: {query}\n\nSimilar content:\n{similar_content}\n\nGenerate a response based on the user query and the provided context."
    
    try:
        response = llm.invoke(prompt)
        return response.content
    except Exception as e:
        print(f"Error asking question: {str(e)}")
        return None

# Streamlit App
st.title("AI Assistant with RAG")

query = st.text_input("Enter your question:")

if st.button("Get Answer") and query:
    with st.spinner("Searching and generating response..."):
        print("query received:", query)
        similar_content = search_similar_content(query)
        print("similar content:", similar_content)
        response = generate_response_with_gemini(query, similar_content)
        print("response generated:", response)
        st.write("**Answer:**")
        st.write(response)
