
%%writefile app.py

import streamlit as st
import pandas as pd
import numpy as np
import joblib

from huggingface_hub import hf_hub_download


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Book Recommendation System",
    page_icon="📚",
    layout="wide"
)


# =====================================================
# 2. CUSTOM CSS
# =====================================================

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


# =====================================================
# 3. HEADER
# =====================================================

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


# =====================================================
# 4. DOWNLOAD AND LOAD TRAINED MODEL
# =====================================================

@st.cache_resource
def load_artifacts():

    model_path = hf_hub_download(
        repo_id="bhanuprakash227/book-recommendation-model",
        filename="book_recommendation_model.pkl",
        repo_type="model"
    )

    artifacts = joblib.load(model_path)

    return artifacts


try:

    with st.spinner("Loading recommendation model..."):

        artifacts = load_artifacts()

except Exception as e:

    st.error("Unable to load the recommendation model.")

    st.exception(e)

    st.stop()


# =====================================================
# 5. LOAD MODEL COMPONENTS
# =====================================================

try:

    user_to_idx = artifacts["user_to_idx"]

    idx_to_book = artifacts["idx_to_book"]

    item_indices = artifacts["item_indices"]

    item_distances = artifacts["item_distances"]

    train_matrix = artifacts["train_matrix"]

    book_lookup = artifacts["book_lookup"]

    popular_books = artifacts["popular_books"]

    train_data = artifacts["train_data"]

except KeyError as e:

    st.error(f"Missing model component: {e}")

    st.stop()


# =====================================================
# 6. PREPARE BOOK LOOKUP
# =====================================================

book_lookup = book_lookup.copy()

# Handle ISBN stored as index instead of column
if "ISBN" not in book_lookup.columns:

    if book_lookup.index.name == "ISBN":

        book_lookup = book_lookup.reset_index()

    else:

        book_lookup = book_lookup.reset_index()

        book_lookup.rename(
            columns={"index": "ISBN"},
            inplace=True
        )


# Convert ISBN to string
book_lookup["ISBN"] = book_lookup["ISBN"].astype(str)

# Remove duplicate ISBN records
book_lookup = book_lookup.drop_duplicates("ISBN")

# Create ISBN-to-book-details dictionary
book_details = (
    book_lookup
    .set_index("ISBN")
    .to_dict("index")
)


# =====================================================
# 7. PERSONALIZED RECOMMENDATIONS
# ITEM-BASED COLLABORATIVE FILTERING
# =====================================================

def recommend_books(user_id, n_recommendations=10):

    # Check whether user exists
    if user_id not in user_to_idx:

        return pd.DataFrame()

    # Get user index
    user_idx = user_to_idx[user_id]

    # Get user ratings
    user_ratings = (
        train_matrix[user_idx]
        .toarray()
        .ravel()
    )

    # Select highly rated books (rating >= 8)
    liked_books = np.where(user_ratings >= 8)[0]

    if len(liked_books) == 0:

        return pd.DataFrame()

    # Books already rated by user
    seen_books = set(
        train_data.loc[
            train_data["User-ID"] == user_id,
            "ISBN"
        ].astype(str)
    )

    scores = {}

    # Find similar books
    for book_idx in liked_books:

        similar_books = item_indices[book_idx]

        similarities = 1 - item_distances[book_idx]

        for similar_idx, similarity in zip(
            similar_books,
            similarities
        ):

            # Skip same book and non-positive similarity
            if similar_idx == book_idx or similarity <= 0:

                continue

            # Convert item index to ISBN
            isbn = str(idx_to_book[int(similar_idx)])

            # Exclude already rated books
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

    # Calculate weighted recommendation score
    for isbn, (weighted_score, similarity_sum) in scores.items():

        if similarity_sum > 0 and isbn in book_details:

            results.append({

                "ISBN": isbn,

                "Recommendation-Score": (
                    weighted_score / similarity_sum
                ),

                "Book-Title": book_details[isbn].get(
                    "Book-Title",
                    "Unknown"
                ),

                "Book-Author": book_details[isbn].get(
                    "Book-Author",
                    "Unknown"
                )

            })

    recommendations = pd.DataFrame(results)

    if recommendations.empty:

        return recommendations

    recommendations = recommendations.sort_values(
        "Recommendation-Score",
        ascending=False
    )

    return recommendations.head(n_recommendations)


# =====================================================
# 8. POPULARITY-BASED RECOMMENDATIONS
# =====================================================

def recommend_popular_books(user_id, n_recommendations=10):

    # Get books already rated by user
    seen_books = set(
        train_data.loc[
            train_data["User-ID"] == user_id,
            "ISBN"
        ].astype(str)
    )

    results = popular_books.copy()

    results["ISBN"] = results["ISBN"].astype(str)

    # Exclude previously rated books
    results = results[
        ~results["ISBN"].isin(seen_books)
    ]

    return results.head(n_recommendations)


# =====================================================
# 9. HYBRID RECOMMENDATION FUNCTION
# =====================================================

def get_recommendations(user_id, n_recommendations=10):

    # First try personalized recommendations
    personalized = recommend_books(
        user_id,
        n_recommendations
    )

    if not personalized.empty:

        return personalized, "Personalized Recommendations"

    # Otherwise use popularity-based fallback
    popular = recommend_popular_books(
        user_id,
        n_recommendations
    )

    return popular, "Popular Books"


# =====================================================
# 10. USER INPUT
# =====================================================

st.subheader("🔍 Find Books You'll Love")

user_id_input = st.text_input(
    "Enter your User ID",
    placeholder="Example: 149598"
)


# =====================================================
# 11. DISPLAY RECOMMENDATIONS
# =====================================================

if st.button("Get Recommendations", type="primary"):

    if not user_id_input.strip().isdigit():

        st.warning("Please enter a valid numeric User ID.")

    else:

        user_id = int(user_id_input)

        recommendations, recommendation_type = (
            get_recommendations(user_id, 10)
        )

        if recommendations.empty:

            st.warning(
                "Sorry! No recommendations are available for this user."
            )

        else:

            st.success(recommendation_type)

            st.subheader("📖 Your Recommended Books")

            for i, (_, book) in enumerate(
                recommendations.iterrows(),
                start=1
            ):

                with st.container(border=True):

                    title = book.get(
                        "Book-Title",
                        "Unknown"
                    )

                    author = book.get(
                        "Book-Author",
                        "Unknown"
                    )

                    if pd.isna(title):

                        title = "Unknown"

                    if pd.isna(author):

                        author = "Unknown"

                    st.markdown(f"### {i}. {title}")

                    st.write(f"**Author:** {author}")

                    st.write(f"**ISBN:** {book['ISBN']}")

                    score = book.get(
                        "Recommendation-Score",
                        book.get("popularity_score", None)
                    )

                    if score is not None and pd.notna(score):

                        st.write(f"**Recommendation Score:** {score:.2f}")


# =====================================================
# 12. FOOTER
# =====================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:gray;">
        Book Recommendation System<br>
        Built using Python | Pandas | Scikit-learn | Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
