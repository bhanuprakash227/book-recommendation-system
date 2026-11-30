

import streamlit as st
import pandas as pd
import numpy as np
import joblib
from huggingface_hub import hf_hub_download

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Book Recommendation System",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Book Recommendation System")
st.markdown(
    "Discover your next favourite book with personalized recommendations."
)

# =====================================================
# LOAD MODEL
# =====================================================

@st.cache_resource
def load_model():

    model_path = hf_hub_download(
        repo_id="bhanuprakash227/book-recommendation-model",
        filename="book_recommendation_model.pkl",
        repo_type="model"
    )

    return joblib.load(model_path)


try:
    data = load_model()

    item_indices = data["item_indices"]
    item_distances = data["item_distances"]
    idx_to_book = data["idx_to_book"]

    books_metadata = data["books_metadata"].copy()
    age_book_stats = data["age_book_stats"].copy()

except Exception as e:
    st.error(f"Error loading recommendation model: {e}")
    st.stop()


# =====================================================
# PREPARE BOOK DATA
# =====================================================

books_metadata["ISBN"] = (
    books_metadata["ISBN"].astype(str)
)

books_metadata = books_metadata.drop_duplicates(
    subset="ISBN"
)

books_metadata = books_metadata.fillna({
    "Book-Title": "Unknown Title",
    "Book-Author": "Unknown Author",
    "Image-URL-M": "",
    "Genre": "General Fiction",
    "Average_Rating": 0,
    "Rating_Count": 0
})

books_metadata["Average_Rating"] = pd.to_numeric(
    books_metadata["Average_Rating"],
    errors="coerce"
).fillna(0)

books_metadata["Rating_Count"] = pd.to_numeric(
    books_metadata["Rating_Count"],
    errors="coerce"
).fillna(0)

book_details = books_metadata.set_index(
    "ISBN"
).to_dict("index")


# Convert index-to-book mapping into book-to-index mapping
if isinstance(idx_to_book, dict):

    book_to_idx = {
        str(isbn): int(index)
        for index, isbn in idx_to_book.items()
    }

else:

    book_to_idx = {
        str(isbn): index
        for index, isbn in enumerate(idx_to_book)
    }


# =====================================================
# FILTER OPTIONS
# =====================================================

st.subheader("🔍 Choose Your Preferences")

col1, col2 = st.columns(2)

with col1:

    available_books = books_metadata["ISBN"].tolist()

    def book_label(isbn):

        details = book_details.get(isbn, {})

        title = details.get("Book-Title", "Unknown")
        author = details.get("Book-Author", "Unknown")

        return f"{title} — {author}"

    selected_books = st.multiselect(
        "📖 Select your favourite books",
        options=available_books,
        format_func=book_label,
        placeholder="Search and select books..."
    )

    genre_options = [
        "All Genres"
    ] + sorted(
        books_metadata["Genre"].dropna().unique().tolist()
    )

    selected_genre = st.selectbox(
        "📚 Select Genre",
        genre_options
    )

with col2:

    minimum_rating = st.slider(
        "⭐ Minimum Average Book Rating",
        min_value=0.0,
        max_value=10.0,
        value=6.0,
        step=0.5
    )

    age_options = [
        "All Age Groups",
        "Under 13",
        "13–17",
        "18–25",
        "26–40",
        "41–60",
        "Above 60"
    ]

    selected_age = st.selectbox(
        "👥 Select Age Group",
        age_options
    )

number_of_recommendations = st.slider(
    "Number of Recommendations",
    min_value=5,
    max_value=20,
    value=10
)

st.caption(
    "Genre labels are approximate classifications. "
    "Age-group preferences are estimated from readers' ratings."
)


# =====================================================
# RECOMMENDATION FUNCTION
# =====================================================

def recommend_books(
    selected_isbns,
    genre,
    min_rating,
    age_group,
    n=10
):

    selected_isbns = set(
        str(isbn) for isbn in selected_isbns
    )

    scores = {}

    # Find similar books from selected favourites
    for isbn in selected_isbns:

        book_idx = book_to_idx.get(isbn)

        if book_idx is None:
            continue

        if book_idx >= len(item_indices):
            continue

        similar_indices = item_indices[book_idx]
        similarities = 1 - item_distances[book_idx]

        for similar_idx, similarity in zip(
            similar_indices,
            similarities
        ):

            if similarity <= 0:
                continue

            try:
                recommended_isbn = str(
                    idx_to_book[int(similar_idx)]
                )

            except (KeyError, IndexError, TypeError):

                try:
                    recommended_isbn = str(
                        idx_to_book[str(int(similar_idx))]
                    )
                except (KeyError, IndexError, TypeError):
                    continue

            if recommended_isbn in selected_isbns:
                continue

            scores[recommended_isbn] = (
                scores.get(recommended_isbn, 0)
                + float(similarity)
            )

    if not scores:
        return pd.DataFrame()

    recommendations = pd.DataFrame([
        {
            "ISBN": isbn,
            "Similarity_Score": score / max(
                len(selected_isbns), 1
            )
        }
        for isbn, score in scores.items()
    ])

    # Add book metadata
    recommendations = recommendations.merge(
        books_metadata,
        on="ISBN",
        how="inner"
    )

    # Genre filter
    if genre != "All Genres":

        recommendations = recommendations[
            recommendations["Genre"] == genre
        ]

    # Minimum average rating filter
    recommendations = recommendations[
        recommendations["Average_Rating"] >= min_rating
    ]

    # Age group rating information
    if age_group != "All Age Groups":

        age_data = age_book_stats[
            age_book_stats["Age_Group"] == age_group
        ][
            ["ISBN", "Age_Average_Rating", "Age_Rating_Count"]
        ].copy()

        recommendations = recommendations.merge(
            age_data,
            on="ISBN",
            how="left"
        )

        recommendations["Age_Average_Rating"] = (
            recommendations["Age_Average_Rating"].fillna(0)
        )

        recommendations["Age_Rating_Count"] = (
            recommendations["Age_Rating_Count"].fillna(0)
        )

        # Use age-group ratings to influence ranking
        recommendations["Final_Score"] = (
            0.7 * recommendations["Similarity_Score"]
            + 0.3 * (
                recommendations["Age_Average_Rating"] / 10
            )
        )

        recommendations["Age_Group_Rating"] = (
            recommendations["Age_Average_Rating"]
        )

    else:

        recommendations["Final_Score"] = (
            recommendations["Similarity_Score"]
        )

        recommendations["Age_Group_Rating"] = np.nan

    recommendations = recommendations.sort_values(
        "Final_Score",
        ascending=False
    )

    return recommendations.head(n).reset_index(drop=True)


# =====================================================
# DISPLAY RECOMMENDATIONS
# =====================================================

if st.button(
    "✨ Recommend Books",
    type="primary",
    use_container_width=True
):

    if not selected_books:

        st.warning(
            "Please select at least one favourite book."
        )

    else:

        with st.spinner(
            "Finding books you may love..."
        ):

            results = recommend_books(
                selected_books,
                selected_genre,
                minimum_rating,
                selected_age,
                number_of_recommendations
            )

        st.divider()

        st.subheader("📖 Your Recommended Books")

        if results.empty:

            st.warning(
                "No books match all your selected filters. "
                "Try lowering the minimum rating or selecting another genre."
            )

        else:

            st.success(
                f"Found {len(results)} recommended books!"
            )

            for i, row in results.iterrows():

                with st.container(border=True):

                    text_col, image_col = st.columns(
                        [4, 1]
                    )

                    with text_col:

                        st.markdown(
                            f"### {i + 1}. {row['Book-Title']}"
                        )

                        st.write(
                            f"**Author:** {row['Book-Author']}"
                        )

                        st.write(
                            f"**Genre:** {row['Genre']}"
                        )

                        st.write(
                            f"**ISBN:** {row['ISBN']}"
                        )

                        st.write(
                            f"**Average Rating:** "
                            f"{row['Average_Rating']:.2f}/10 "
                            f"({int(row['Rating_Count'])} ratings)"
                        )

                        st.write(
                            f"**Recommendation Score:** "
                            f"{row['Final_Score']:.3f}"
                        )

                        if selected_age != "All Age Groups":

                            if row["Age_Group_Rating"] > 0:

                                st.write(
                                    f"**{selected_age} reader rating:** "
                                    f"{row['Age_Group_Rating']:.2f}/10"
                                )

                            else:

                                st.caption(
                                    "Not enough age-group rating data "
                                    "for this book."
                                )

                    with image_col:

                        image_url = row["Image-URL-M"]

                        if (
                            isinstance(image_url, str)
                            and image_url.startswith(("http://", "https://"))
                        ):

                            st.image(
                                image_url,
                                use_container_width=True
                            )

                        else:

                            st.markdown("📕")
                            st.caption("Cover unavailable")


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center;">
        <p>📚 Book Recommendation System</p>
        <p>Powered by Item-Based Collaborative Filtering</p>
    </div>
    """,
    unsafe_allow_html=True
)
