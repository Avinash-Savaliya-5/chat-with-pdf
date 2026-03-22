import streamlit as st
import requests
import json

# Backend API URLs
API_BASE_URL = "http://127.0.0.1:5000"
UPLOAD_URL = f"{API_BASE_URL}/upload"
CHAT_URL = f"{API_BASE_URL}/chat"
SUMMARY_URL = f"{API_BASE_URL}/summary"

# Streamlit Page Config
st.set_page_config(
    page_title="Chat with PDF",
    page_icon="📄",
    layout="wide"
)

# Custom Styling
st.markdown("""
<style>
    .stChatInput {
        position: fixed;
        bottom: 3rem;
    }
    .user-message {
        background-color: #2b313e;
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 0.5rem;
    }
    .bot-message {
        background-color: #475063;
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.title("📄 Chat with PDF")

# Session State Initialization
if "messages" not in st.session_state:
    st.session_state.messages = []

if "file_uploaded" not in st.session_state:
    st.session_state.file_uploaded = False

if "summary" not in st.session_state:
    st.session_state.summary = ""

# Sidebar - File Upload & Summary
with st.sidebar:
    st.header("Upload Document")
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])

    if uploaded_file is not None:
        if not st.session_state.file_uploaded:
            with st.spinner("Processing document..."):
                try:
                    files = {"file": (uploaded_file.name, uploaded_file, uploaded_file.type)}
                    response = requests.post(UPLOAD_URL, files=files)
                    
                    if response.status_code == 200:
                        st.success("File processed successfully!")
                        st.session_state.file_uploaded = True
                    else:
                        st.error(f"Error: {response.json().get('error', 'Unknown error')}")
                except Exception as e:
                    st.error(f"Connection Error: {e}")

    st.markdown("---")
    
    if st.session_state.file_uploaded:
        if st.button("Generate Summary"):
            with st.spinner("Generating summary..."):
                try:
                    # Summary is streamed
                    response = requests.get(SUMMARY_URL, stream=True)
                    if response.status_code == 200:
                        summary_placeholder = st.empty()
                        full_summary = ""
                        for chunk in response.iter_content(chunk_size=1024):
                            if chunk:
                                text_chunk = chunk.decode("utf-8")
                                full_summary += text_chunk
                                summary_placeholder.markdown(full_summary)
                        st.session_state.summary = full_summary
                    else:
                        st.error("Failed to fetch summary")
                except Exception as e:
                    st.error(f"Error: {e}")

# Main Chat Interface
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask a question about your document..."):
    if not st.session_state.file_uploaded:
        st.error("Please upload a document first.")
    else:
        # Add user message to history
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Get bot response
        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            full_response = ""
            
            try:
                # Chat response is streamed
                response = requests.post(
                    CHAT_URL, 
                    json={"question": prompt}, 
                    stream=True
                )
                
                if response.status_code == 200:
                    for chunk in response.iter_content(chunk_size=None):
                        if chunk:
                            text_chunk = chunk.decode("utf-8")
                            full_response += text_chunk
                            message_placeholder.markdown(full_response + "▌")
                    
                    message_placeholder.markdown(full_response)
                    st.session_state.messages.append({"role": "assistant", "content": full_response})
                else:
                    error_msg = response.json().get('answer', 'Error generating response')
                    st.error(error_msg)
            except Exception as e:
                st.error(f"Connection Error: {e}")
