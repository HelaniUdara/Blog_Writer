import streamlit as st
from Blog_writer import app
import os
import requests
from dotenv import load_dotenv

load_dotenv()

def publish_to_medium(title, content):
    headers = {
        "Authorization": f"Bearer {os.getenv('MEDIUM_TOKEN')}",
        "Content-Type": "application/json"
    }

    payload = {
        "title": title,
        "contentFormat": "markdown",
        "content": content,
        "publishStatus": "public"
    }

    requests.post(
        "https://api.medium.com/v1/users/me/posts",
        headers=headers,
        json=payload
    )


st.title("📝 Medium Blog Agent")

topic = st.text_input("Enter a topic")

if st.button("Generate Article"):
    result = app.invoke({"topic": topic})
    st.subheader("Draft Article")
    st.write(result["article"])

    if st.button("Publish to Medium"):
        publish_to_medium(result["title"], result["article"])
        st.success("Published successfully!")
