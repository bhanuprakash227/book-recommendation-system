
import streamlit as st
import pandas as pd
import numpy as np
import os

from huggingface_hub import hf_hub_download
import joblib

# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="Book Recommendation System",
    page_icon="📚",
    layout="wide"
)

# ---------------------------------
# CUSTOM CSS
# ---------------------------------

st.markdown("""
<style>
.main {
    background-color: #f7f8fc;
}
.title {
    text-align: center;
    color: #243b55;
    font-size: 38px;
    font-weight: bold;
}
.subtitle {
    text-align: center;
    color: #52616b;
    font-size: 17px;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------
# DOWNLOAD AND LOAD MODEL
# ---------------------------------

@st.cache_resource
def load_artifacts():

    model_path = hf_hub_download(
        repo_id="bhanuprakash227/book-recommendation-model",
        filename="book_recommendation_model.pkl",
        repo_type="model"
    )

    return joblib.load(model_path)


try:
    with st.spinner("Loading recommendation model..."):
        artifacts = load_artifacts()

except Exception as e:
    st.error("Unable to download or load the recommendation model.")
    st.exception(e)
    st.stop()


# ---------------------------------
# LOAD MODEL COMPONENTS
# ---------------------------------

user_to_idx = artifacts["user_to_idx"]
idx_to_book = artifacts["idx_to_book"]

item_indices = artifacts["item_indices"]
item_distances = artifacts["item_distances"]

train_matrix = artifacts["train_matrix"]
book_lookup = artifacts["book_lookup"]
popular_books = artifacts["popular_books"]
train_data = artifacts["train_data"]


# Create ISBN-to-book-details lookup
book_lookup = book_lookup.copy()
book_lookup["ISBN"] = book_lookup["ISBN"].astype(str)

book_details = (
    book_lookup.drop_duplicates("ISBN")
    .set_index("ISBN")
    .to_dict("index")
)

# ---------------------------------
# HEADER
# ---------------------------------

st.markdown(
    '<div class="title">📚 Book Recommendation System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Discover your next favourite book with personalized recommendations'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ---------------------------------
# PERSONALIZED RECOMMENDATIONS
# ---------------------------------

def recommend_books(user_id, n_recommendations=10):

    if user_id not in user_to_idx:
        return pd.DataFrame()

    user_idx = user_to_idx[user_id]

    user_ratings = train_matrix[user_idx].toarray().ravel()

    # Books rated 8 or above
    liked_books = np.where(user_ratings >= 8)[0]

    if len(liked_books) == 0:
        return pd.DataFrame()

    # Books already rated by this user
    seen_books = set(
        train_data.loc[
            train_data["User-ID"] == user_id, "ISBN"
        ].astype(str)
    )

    scores = {}

    for book_idx in liked_books:

        similar_books = item_indices[book_idx]
        similarities = 1 - item_distances[book_idx]

        for similar_idx, similarity in zip(
            similar_books, similarities
        ):

            if similar_idx == book_idx or similarity <= 0:
                continue

            # Use the saved index-to-ISBN mapping
            isbn = str(idx_to_book[int(similar_idx)])

            if isbn in seen_books:
                continue

            rating = user_ratings[book_idx]

            if isbn not in scores:
                scores[isbn] = [0.0, 0.0]

            scores[isbn][0] += similarity * rating
            scores[isbn][1] += similarity

    if not scores:
        return pd.DataFrame()

    results = []

    for isbn, (weighted_score, similarity_sum) in scores.items():

        if similarity_sum > 0 and isbn in book_details:

            results.append({
                "ISBN": isbn,
                "Recommendation-Score": (
                    weighted_score / similarity_sum
                ),
                "Book-Title": book_details[isbn].get(
                    "Book-Title", "Unknown"
                ),
                "Book-Author": book_details[isbn].get(
                    "Book-Author", "Unknown"
                )
            })

    recommendations = pd.DataFrame(results)

    if recommendations.empty:
        return recommendations

    return recommendations.sort_values(
        "Recommendation-Score",
        ascending=False
    ).head(n_recommendations)


# ---------------------------------
# POPULARITY-BASED FALLBACK
# ---------------------------------

def recommend_popular_books(user_id, n_recommendations=10):

    seen_books = set(
        train_data.loc[
            train_data["User-ID"] == user_id, "ISBN"
        ].astype(str)
    )

    results = popular_books.copy()
    results["ISBN"] = results["ISBN"].astype(str)

    results = results[
        ~results["ISBN"].isin(seen_books)
    ].head(n_recommendations)

    return results


# ---------------------------------
# GET RECOMMENDATIONS
# ---------------------------------

def get_recommendations(user_id, n_recommendations=10):

    personalized = recommend_books(
        user_id, n_recommendations
    )

    if not personalized.empty:
        return personalized, "Personalized Recommendations"

    popular = recommend_popular_books(
        user_id, n_recommendations
    )

    return popular, "Popular Books"


# ---------------------------------
# USER INPUT
# ---------------------------------

st.subheader("Find Books You'll Love")

user_id_input = st.text_input(
    "Enter your User ID",
    placeholder="Example: 149598"
)

if st.button("Get Recommendations", type="primary"):

    if not user_id_input.strip().isdigit():

        st.warning("Please enter a valid numeric User ID.")

    else:

        user_id = int(user_id_input)

        recommendations, recommendation_type = (
            get_recommendations(user_id, 10)
        )

        if recommendations.empty:

            st.warning("Sorry! No recommendations are available.")

        else:

            st.success(recommendation_type)

            st.subheader("Your Recommended Books")

            for i, (_, book) in enumerate(
                recommendations.iterrows(), start=1
            ):

                with st.container(border=True):

                    st.markdown(
                        f"### {i}. {book.get('Book-Title', 'Unknown')}"
                    )

                    author = book.get("Book-Author", "Unknown")

                    if pd.isna(author):
                        author = "Unknown"

                    st.write(f"**Author:** {author}")
                    st.write(f"**ISBN:** {book['ISBN']}")

                    score = book.get(
                        "Recommendation-Score",
                        book.get("popularity_score", None)
                    )

                    if score is not None and pd.notna(score):
                        st.write(f"**Score:** {score:.2f}")


# ---------------------------------
# FOOTER
# ---------------------------------

st.divider()

st.caption(
    "Book Recommendation System | "
    "Python • Pandas • Scikit-learn • Streamlit"
)
