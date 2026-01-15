import argparse
import pandas as pd
import faiss
import requests
import numpy as np

DIM = 4096

def create_textual_representation(row):
    textual_representation = f'''Type: {row['type']},
Title: {row['title']},
Director: {row['director']},
Cast: {row['cast']},
Released: {row['release_year']},
Genres: {row['listed_in']},

Description: {row['description']}'''

    return textual_representation

def train(df):
    index = faiss.IndexFlatL2(DIM)

    X = np.zeros((len(df['textual_representation']), DIM), dtype='float32')

    for i, representation in enumerate(df['textual_representation']):
        if i % 200 == 0:
            print(f'Processing row {i}/{len(df["textual_representation"])}')

        response = requests.post(
            'http://localhost:11434/api/embeddings',
            json={'model': 'llama2',
                'prompt': representation
            }
        )

        embedding = response.json()['embedding']
        X[i] = np.array(embedding)

    faiss.write_index(index, 'index')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', action='store_true', help='Train the FAISS index')

    df = pd.read_csv('netflix_titles.csv')
    df['textual_representation'] = df.apply(create_textual_representation, axis=1)

    if parser.parse_args().train:
        train(df)

    index = faiss.read_index('index')

    favourite_movie = df.iloc[1358]
    response = requests.post(
        'http://localhost:11434/api/embeddings',
        json={'model': 'llama2',
            'prompt': favourite_movie['textual_representation']
        }
    )

    embedding = np.array([response.json()['embedding']], dtype='float32')
    D, I = index.search(embedding, 5)
    print(I.flatten())
    best_matches = np.array(df['textual_representation'])[I.flatten()]
    # for match in best_matches:
    #     print(match)
    #     print('---')