import streamlit as st
from streamlit_extras.card import card
import pandas as pd
import numpy as np
import faiss
import requests
import os

# GITHUB_TOKEN = os.environ["GITHUB_TOKEN"]
DF = pd.read_csv('netflix_titles_with_textual_representation.csv')
MOVIE_TITLES = DF['title'].tolist()

def get_recommendation(movie_title, num_recommendations):
    # response = requests.post(
    #     "https://models.inference.ai.azure.com/embeddings",
    #     headers={
    #         "Authorization": f"Bearer {GITHUB_TOKEN}",
    #         "Content-Type": "application/json",
    #     },
    #     json={
    #         "model": "text-embedding-3-small",
    #         "input": representation,
    #     },
    #     timeout=30,
    # )
    # response.raise_for_status()
    # embedding = response.json()["data"][0]["embedding"]

    index = faiss.read_index('index')

    favourite_movie = DF[DF['title'] == movie_title]
    response = requests.post(
        'http://localhost:11434/api/embeddings',
        json={'model': 'llama2',
            'prompt': favourite_movie['textual_representation'].iloc[0]
        }
    )

    embedding = np.array([response.json()['embedding']], dtype='float32')
    _, I = index.search(embedding, num_recommendations)
    best_matches = np.array(DF['textual_representation'])[I.flatten()]

    return best_matches

def parse_movie_string(s):
    result = {}
    parts = s.split("\n\nDescription:", 1)

    metadata = parts[0]
    description = parts[1].strip() if len(parts) > 1 else ""

    for line in metadata.split("\n"):
        line = line.strip().rstrip(",")
        if ":" in line:
            key, value = line.split(":", 1)
            result[key.strip()] = value.strip()
    result["Description"] = description
    
    return result

def movie_card(movie):
    director = movie.get("Director", "Unknown")
    cast = movie.get("Cast", "Unknown")
    
    if director == "nan":
        director = "Not listed"
    if cast == "nan":
        cast = "Not listed"

    st.markdown(
        f"""
        <div style="
            border: 1px solid #e6e6e6;
            border-radius: 14px;
            padding: 16px;
            margin-bottom: 16px;
        ">
            <h4 style="margin-bottom: 4px;">
                {movie.get("Title", "Untitled")}
            </h4>
            <p style="color:#666; margin: 0 0 8px 0;"><em>
                {movie.get("Released", "—")} • {movie.get("Genres", "")}
            </em></p>
            <p style="margin: 4px 0;">
                <strong>Director:</strong> {director}
            </p>
            <p style="margin: 4px 0;">
                <strong>Cast:</strong> {cast}
            </p>
            <p style="margin-top: 10px;">
                {movie.get("Description", "")}
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

st.title("🎬 Find Your Next Movie")
st.text("Get movie recommendations based on your favorite movie!")

st.divider()

st.subheader("Start with a movie you already like")
with st.form("movie_form"):
    movie_input = st.selectbox("Enter a movie title:", options=MOVIE_TITLES, index=None, placeholder="Start typing...", help="We’ll recommend from the movies we know best.")
    num_recommendations = st.slider("Number of recommendations", 3, 10, 5)

    # Every form must have a submit button.
    submitted = st.form_submit_button("Find Recommendations")
    if submitted:
        with st.spinner("Finding recommendations..."):
            try:
                best_matches = get_recommendation(movie_input, num_recommendations)
                st.success("Here are some movies you might like based on your input!")
                for movie in best_matches:
                    movie_dict = parse_movie_string(movie)

                    with st.container():
                        movie_card(movie_dict)
            except Exception as e:
                st.error(f"An error occurred: {e}")