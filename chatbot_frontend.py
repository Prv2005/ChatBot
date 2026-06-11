import streamlit as st
from chatbot import workflow
from langchain_core.messages import HumanMessage

user_input = st.chat_input('Type Here...')

if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []


for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.text(message['content'])


if user_input:

    st.session_state['message_history'].append({'role': 'user', 'content': user_input})

    with st.chat_message('user'):
        st.text(user_input)

    output = workflow.invoke({'message': [HumanMessage(content=user_input)]}, config={"configurable": {"thread_id": "default_thread"}})

    st.session_state['message_history'].append({'role': 'assistant', 'content': output['message'][-1].content})
    with st.chat_message('assistant'):
        st.text(output['message'][-1].content)