import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

file_path_1 = "source_code/All Electronics.csv"
file_path_2 = "source_code/Air Conditioners.csv"
file_path_3 = "source_code/Amazon Fashion.csv"

df1 = pd.read_csv(file_path_1)
df2 = pd.read_csv(file_path_2)
df3 = pd.read_csv(file_path_3)

df = pd.concat([df1, df2, df3], ignore_index=True)
df = df.fillna('')

df['combined_features'] = df['name'] + " " + df['category'] + " " + df['description']

vectorizer = TfidfVectorizer(stop_words='english')
feature_vectors = vectorizer.fit_transform(df['combined_features'])

similarity = cosine_similarity(feature_vectors)

def recommend(product_name):
    product_name = product_name.lower()
    matching = df[df['name'].str.lower().str.contains(product_name)]

    if matching.empty:
        return []

    index = matching.index[0]
    similarity_scores = list(enumerate(similarity[index]))
    sorted_products = sorted(similarity_scores, key=lambda x: x[1], reverse=True)

    recommended_products = []
    for i in sorted_products[1:6]:
        recommended_products.append(df.iloc[i[0]]['name'])

    return recommended_products

st.title("🛒 Product Recommendation System")
product_input = st.text_input("Enter product name:")

if st.button("Recommend") and product_input:
    results = recommend(product_input)

    if results:
        st.write("### Recommended Products:")
        for item in results:
            st.write("- ", item)
    else:
        st.write("No recommendations found.")