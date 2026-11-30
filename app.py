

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

st.title("📚 Book Recommendation System")

st.markdown(
    "Discover your next favourite book with personalized recommendations."
)

st.divider()


# =====================================================
# 2. LOAD TRAINED MODEL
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

    st.error(f"Unable to load recommendation model: {e}")
    st.stop()


# =====================================================
# 3. PREPARE BOOK DATA
# =====================================================

books_metadata["ISBN"] = (
    books_metadata["ISBN"].astype(str)
)

books_metadata = books_metadata.drop_duplicates(
    subset="ISBN"
).copy()

books_metadata["Book-Title"] = (
    books_metadata["Book-Title"].fillna("Unknown Title")
)

books_metadata["Book-Author"] = (
    books_metadata["Book-Author"].fillna("Unknown Author")
)

books_metadata["Genre"] = (
    books_metadata["Genre"].fillna("General Fiction")
)

books_metadata["Image-URL-M"] = (
    books_metadata["Image-URL-M"].fillna("")
)

books_metadata["Average_Rating"] = pd.to_numeric(
    books_metadata["Average_Rating"],
    errors="coerce"
).fillna(0)

books_metadata["Rating_Count"] = pd.to_numeric(
    books_metadata["Rating_Count"],
    errors="coerce"
).fillna(0)


# Create ISBN lookup
book_details = books_metadata.set_index(
    "ISBN"
).to_dict("index")


# =====================================================
# 4. CREATE BOOK INDEX MAPPING
# =====================================================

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
# 5. PREPARE AGE DATA
# =====================================================

age_book_stats["ISBN"] = (
    age_book_stats["ISBN"].astype(str)
)

age_book_stats["Age_Group"] = (
    age_book_stats["Age_Group"].astype(str)
)

age_book_stats["Age_Average_Rating"] = pd.to_numeric(
    age_book_stats["Age_Average_Rating"],
    errors="coerce"
).fillna(0)

age_book_stats["Age_Rating_Count"] = pd.to_numeric(
    age_book_stats["Age_Rating_Count"],
    errors="coerce"
).fillna(0)


# =====================================================
# 6. USER PREFERENCES
# =====================================================

st.subheader("🔍 Choose Your Preferences")

col1, col2 = st.columns(2)


# -----------------------------------------------------
# LEFT COLUMN: BOOK SEARCH
# -----------------------------------------------------

with col1:

    st.markdown("### 📖 Select Favourite Books")

    if "selected_books" not in st.session_state:

        st.session_state.selected_books = []

    search_query = st.text_input(
        "Search by book title or author",
        placeholder="Example: Harry Potter"
    )

    # Only show books supported by the trained model
    searchable_books = books_metadata[
        books_metadata["ISBN"].isin(book_to_idx.keys())
    ].copy()

    if search_query.strip():

        search_results = searchable_books[
            searchable_books["Book-Title"].str.contains(
                search_query,
                case=False,
                na=False,
                regex=False
            )
            |
            searchable_books["Book-Author"].str.contains(
                search_query,
                case=False,
                na=False,
                regex=False
            )
        ].copy()

        search_results = search_results.sort_values(
            ["Rating_Count", "Book-Title"],
            ascending=[False, True]
        ).head(50)

    else:

        search_results = searchable_books.head(0)

    # Display search results
    if not search_results.empty:

        search_options = search_results["ISBN"].tolist()

        selected_option = st.selectbox(
            "Select a book",
            options=search_options,
            format_func=lambda isbn: (
                f"{book_details[isbn]['Book-Title']} — "
                f"{book_details[isbn]['Book-Author']}"
            ),
            key="book_search_select"
        )

        if st.button("➕ Add Book"):

            if selected_option not in st.session_state.selected_books:

                st.session_state.selected_books.append(
                    selected_option
                )

                st.rerun()

            else:

                st.info("This book is already selected.")

    elif search_query.strip():

        st.warning("No matching books found.")

    else:

        st.caption(
            "Search for a book and add it to your favourites."
        )

    # Display selected books
    st.markdown("### Your Selected Books")

    if st.session_state.selected_books:

        for isbn in st.session_state.selected_books:

            details = book_details.get(isbn, {})

            st.write(
                f"📘 {details.get('Book-Title', 'Unknown Title')}"
            )

        if st.button("🗑️ Clear Selected Books"):

            st.session_state.selected_books = []

            st.rerun()

    else:

        st.info("Please add at least one favourite book.")

    selected_books = st.session_state.selected_books


# -----------------------------------------------------
# RIGHT COLUMN: FILTERS
# -----------------------------------------------------

with col2:

    st.markdown("### ⚙️ Recommendation Filters")

    genre_options = [
        "All Genres"
    ] + sorted(
        books_metadata["Genre"].dropna().unique().tolist()
    )

    selected_genre = st.selectbox(
        "📚 Select Genre",
        options=genre_options
    )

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
        options=age_options
    )

    number_of_recommendations = st.slider(
        "Number of Recommendations",
        min_value=5,
        max_value=20,
        value=10
    )

st.caption(
    "Genre classifications are approximate. "
    "Age-group preferences are based on historical reader ratings, "
    "not verified age suitability."
)

st.divider()


# =====================================================
# 7. RECOMMENDATION FUNCTION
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

    # Find similar books for each selected favourite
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

            similar_idx = int(similar_idx)

            try:

                if isinstance(idx_to_book, dict):

                    recommended_isbn = str(
                        idx_to_book.get(
                            similar_idx,
                            idx_to_book.get(str(similar_idx))
                        )
                    )

                else:

                    recommended_isbn = str(
                        idx_to_book[similar_idx]
                    )

            except (KeyError, IndexError, TypeError):

                continue

            if recommended_isbn in selected_isbns:
                continue

            if recommended_isbn not in book_details:
                continue

            scores[recommended_isbn] = (
                scores.get(recommended_isbn, 0)
                + float(similarity)
            )

    if not scores:

        return pd.DataFrame()

    # Convert scores to DataFrame
    recommendations = pd.DataFrame([
        {
            "ISBN": isbn,
            "Similarity_Score": score / max(
                len(selected_isbns), 1
            )
        }
        for isbn, score in scores.items()
    ])

    # Add book information
    recommendations = recommendations.merge(
        books_metadata,
        on="ISBN",
        how="inner"
    )

    # -------------------------------------------------
    # GENRE FILTER
    # -------------------------------------------------

    if genre != "All Genres":

        recommendations = recommendations[
            recommendations["Genre"] == genre
        ]

    # -------------------------------------------------
    # MINIMUM RATING FILTER
    # -------------------------------------------------

    recommendations = recommendations[
        recommendations["Average_Rating"] >= min_rating
    ]

    if recommendations.empty:

        return pd.DataFrame()

    # -------------------------------------------------
    # AGE GROUP PREFERENCE
    # -------------------------------------------------

    if age_group != "All Age Groups":

        age_data = age_book_stats[
            age_book_stats["Age_Group"] == age_group
        ][
            [
                "ISBN",
                "Age_Average_Rating",
                "Age_Rating_Count"
            ]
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

        # Use age-group ratings when available.
        # Fall back to overall rating if no group data exists.
        recommendations["Age_Preference_Score"] = np.where(
            recommendations["Age_Rating_Count"] > 0,
            recommendations["Age_Average_Rating"] / 10,
            recommendations["Average_Rating"] / 10
        )

        recommendations["Final_Score"] = (
            0.7 * recommendations["Similarity_Score"]
            + 0.3 * recommendations["Age_Preference_Score"]
        )

    else:

        recommendations["Final_Score"] = (
            recommendations["Similarity_Score"]
        )

        recommendations["Age_Average_Rating"] = np.nan
        recommendations["Age_Rating_Count"] = 0

    # Sort recommendations
    recommendations = recommendations.sort_values(
        "Final_Score",
        ascending=False
    )

    return recommendations.head(n).reset_index(drop=True)


# =====================================================
# 8. GENERATE RECOMMENDATIONS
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
                selected_isbns=selected_books,
                genre=selected_genre,
                min_rating=minimum_rating,
                age_group=selected_age,
                n=number_of_recommendations
            )

        st.divider()

        st.subheader("📖 Your Recommended Books")

        if results.empty:

            st.warning(
                "No books match your selected preferences. "
                "Try another genre or lower the minimum rating."
            )

        else:

            st.success(
                f"Found {len(results)} recommended books!"
            )

            # Display each book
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
                            f"{row['Average_Rating']:.2f}/10"
                        )

                        st.write(
                            f"**Number of Ratings:** "
                            f"{int(row['Rating_Count'])}"
                        )

                        st.write(
                            f"**Recommendation Score:** "
                            f"{row['Final_Score']:.3f}"
                        )

                        if selected_age != "All Age Groups":

                            if row["Age_Rating_Count"] > 0:

                                st.write(
                                    f"**{selected_age} Reader Rating:** "
                                    f"{row['Age_Average_Rating']:.2f}/10"
                                )

                            else:

                                st.caption(
                                    "No separate rating data for this age group."
                                )

                    with image_col:

                        image_url = row["Image-URL-M"]

                        if (
                            isinstance(image_url, str)
                            and image_url.startswith(
                                ("http://", "https://")
                            )
                        ):

                            st.image(
                                image_url,
                                use_container_width=True
                            )

                        else:

                            st.markdown("📕")
                            st.caption("Cover unavailable")


# =====================================================
# 9. FOOTER
# =====================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; padding:10px;">

        <h4>📚 Book Recommendation System</h4>

        <p>
            Powered by Item-Based Collaborative Filtering
        </p>

        <p style="color:gray;">
            Discover books that match your interests.
        </p>

    </div>
    """,
    unsafe_allow_html=True
)
