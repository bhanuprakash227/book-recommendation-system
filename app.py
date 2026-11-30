

import streamlit as st
import pandas as pd
import numpy as np
import joblib

from huggingface_hub import hf_hub_download


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Book Recommendation System",
    page_icon="📚",
    layout="wide"
)


# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():

    model_path = hf_hub_download(
        repo_id="bhanuprakash227/book-recommendation-model",
        filename="book_recommendation_model.pkl",
        repo_type="model"
    )

    data = joblib.load(model_path)

    return data


try:
    data = load_model()

except Exception as e:
    st.error("Unable to load the recommendation model.")
    st.exception(e)
    st.stop()


# ==========================================
# LOAD MODEL DATA
# ==========================================

book_to_idx = {
    str(isbn).strip(): int(index)
    for isbn, index in data["book_to_idx"].items()
}

idx_to_book = {
    int(index): str(isbn).strip()
    for index, isbn in data["idx_to_book"].items()
}

item_indices = data["item_indices"]
item_distances = data["item_distances"]

books_metadata = data["books_metadata"].copy()
age_book_stats = data["age_book_stats"].copy()

# Normalize ISBN values
books_metadata["ISBN"] = (
    books_metadata["ISBN"].astype(str).str.strip()
)

age_book_stats["ISBN"] = (
    age_book_stats["ISBN"].astype(str).str.strip()
)

# Ensure numerical columns are numeric
for column in ["Average_Rating", "Rating_Count"]:
    books_metadata[column] = pd.to_numeric(
        books_metadata[column], errors="coerce"
    )

books_metadata["Average_Rating"] = (
    books_metadata["Average_Rating"].fillna(0)
)

books_metadata["Rating_Count"] = (
    books_metadata["Rating_Count"].fillna(0)
)

# Only books present in the Item-KNN model can be used
searchable_books = books_metadata[
    books_metadata["ISBN"].isin(book_to_idx.keys())
].copy()

# Remove duplicate ISBN entries
searchable_books = searchable_books.drop_duplicates(
    subset=["ISBN"]
)


# ==========================================
# SESSION STATE
# ==========================================

if "selected_books" not in st.session_state:
    st.session_state.selected_books = []


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def get_book_title(isbn):

    matched = books_metadata[
        books_metadata["ISBN"] == str(isbn)
    ]

    if not matched.empty:
        return str(matched.iloc[0]["Book-Title"])

    return str(isbn)


def apply_filters(
    recommendations,
    genre,
    min_rating,
    age_group,
    number_of_books
):

    result = recommendations.copy()

    # Genre filter
    if genre != "All Genres" and "Genre" in result.columns:
        result = result[
            result["Genre"].fillna("Unknown") == genre
        ]

    # Minimum overall rating filter
    result = result[
        result["Average_Rating"] >= min_rating
    ]

    # Age group preference
    if age_group != "All Age Groups":

        age_data = age_book_stats[
            age_book_stats["Age_Group"] == age_group
        ][["ISBN", "Age_Average_Rating", "Age_Rating_Count"]]

        result = result.merge(
            age_data,
            on="ISBN",
            how="left"
        )

        # Use age-group rating when available.
        # Otherwise retain the overall rating as fallback.
        result["Display_Rating"] = result[
            "Age_Average_Rating"
        ].fillna(result["Average_Rating"])

        result["Sort_Rating"] = result["Display_Rating"]

        result = result.sort_values(
            by=["Sort_Rating", "Rating_Count"],
            ascending=False
        )

    else:

        result["Display_Rating"] = result["Average_Rating"]

        result = result.sort_values(
            by=["Average_Rating", "Rating_Count"],
            ascending=False
        )

    # Remove helper columns
    result = result.drop(
        columns=["Sort_Rating"],
        errors="ignore"
    )

    # Return requested number of books
    return result.head(number_of_books).reset_index(drop=True)


# ==========================================
# PERSONALIZED RECOMMENDATION FUNCTION
# ==========================================

def recommend_books(
    favourite_isbns,
    genre,
    min_rating,
    age_group,
    number_of_books
):

    scores = {}

    selected_isbns = {
        str(isbn).strip() for isbn in favourite_isbns
    }

    # Find similar books for every selected favourite
    for isbn in selected_isbns:

        if isbn not in book_to_idx:
            continue

        book_index = book_to_idx[isbn]

        if book_index >= len(item_indices):
            continue

        neighbors = item_indices[book_index]
        distances = item_distances[book_index]

        for neighbor_index, distance in zip(
            neighbors, distances
        ):

            similar_isbn = idx_to_book.get(
                int(neighbor_index)
            )

            if similar_isbn is None:
                continue

            # Do not recommend selected favourite books
            if similar_isbn in selected_isbns:
                continue

            similarity = max(0, 1 - float(distance))

            scores[similar_isbn] = (
                scores.get(similar_isbn, 0) + similarity
            )

    if not scores:
        return pd.DataFrame()

    # Convert recommendation scores into a DataFrame
    score_df = pd.DataFrame(
        [
            {"ISBN": isbn, "Similarity_Score": score}
            for isbn, score in scores.items()
        ]
    )

    # Attach book details
    recommendations = score_df.merge(
        books_metadata,
        on="ISBN",
        how="inner"
    )

    # Average similarity across selected books
    recommendations["Similarity_Score"] = (
        recommendations["Similarity_Score"]
        / max(len(selected_isbns), 1)
    )

    # Apply common filters
    recommendations = apply_filters(
        recommendations,
        genre,
        min_rating,
        age_group,
        number_of_books
    )

    # Rank primarily by similarity, then rating
    recommendations = recommendations.sort_values(
        by=["Similarity_Score", "Display_Rating"],
        ascending=False
    )

    return recommendations.head(
        number_of_books
    ).reset_index(drop=True)


# ==========================================
# POPULAR RECOMMENDATION FUNCTION
# ==========================================

def popular_recommendations(
    genre,
    min_rating,
    age_group,
    number_of_books
):

    recommendations = apply_filters(
        books_metadata,
        genre,
        min_rating,
        age_group,
        number_of_books
    )

    return recommendations


# ==========================================
# DISPLAY BOOK RECOMMENDATIONS
# ==========================================

def display_recommendations(recommendations):

    if recommendations.empty:

        st.warning(
            "No books found for these preferences. "
            "Try lowering the minimum rating or changing the filters."
        )
        return

    st.success(
        f"Found {len(recommendations)} recommended books!"
    )

    for _, book in recommendations.iterrows():

        col1, col2 = st.columns([1, 4])

        with col1:

            image_url = book.get("Image-URL-M")

            if pd.notna(image_url) and str(image_url).strip():
                try:
                    st.image(
                        image_url,
                        width=130
                    )
                except Exception:
                    st.caption("Cover image unavailable")
            else:
                st.caption("Cover image unavailable")

        with col2:

            st.markdown(
                f"### {book.get('Book-Title', 'Unknown Title')}"
            )

            st.write(
                f"**Author:** {book.get('Book-Author', 'Unknown')}"
            )

            rating = book.get(
                "Display_Rating",
                book.get("Average_Rating", 0)
            )

            st.write(f"**Average Rating:** {rating:.2f}/10")

            st.write(
                f"**Total Ratings:** "
                f"{int(book.get('Rating_Count', 0))}"
            )

            st.write(
                f"**Genre:** {book.get('Genre', 'Unknown')}"
            )

        st.divider()


# ==========================================
# APP HEADER
# ==========================================

st.title("📚 Book Recommendation System")

st.write(
    "Discover your next favourite book with "
    "popular and personalized recommendations."
)

st.divider()


# ==========================================
# SECTION 1: FILTERS
# Always visible in both modes
# ==========================================

st.subheader("⚙️ Choose Your Preferences")

filter_col1, filter_col2 = st.columns(2)

with filter_col1:

    genre_options = ["All Genres"] + sorted(
        books_metadata["Genre"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    genre = st.selectbox(
        "📖 Genre",
        genre_options
    )

    min_rating = st.slider(
        "⭐ Minimum Rating",
        min_value=0.0,
        max_value=10.0,
        value=6.0,
        step=0.5
    )

with filter_col2:

    age_options = [
        "All Age Groups",
        "Under 13",
        "13–17",
        "18–25",
        "26–40",
        "41–60",
        "Above 60"
    ]

    age_group = st.selectbox(
        "👥 Age Group",
        age_options
    )

    number_of_books = st.slider(
        "📚 Number of Recommendations",
        min_value=5,
        max_value=20,
        value=10,
        step=1
    )


st.divider()


# ==========================================
# SECTION 2: SEARCH AND FAVOURITE BOOKS
# ==========================================

st.subheader("🔍 Find Favourite Books")

st.caption(
    "Search by book title or author. "
    "Adding favourites is optional."
)

search_query = st.text_input(
    "Search by book title or author",
    placeholder="Example: Harry Potter or J. K. Rowling"
)

if search_query.strip():

    query = search_query.strip()

    title_matches = searchable_books[
        searchable_books["Book-Title"]
        .fillna("")
        .astype(str)
        .str.contains(query, case=False, regex=False)
    ]

    author_matches = searchable_books[
        searchable_books["Book-Author"]
        .fillna("")
        .astype(str)
        .str.contains(query, case=False, regex=False)
    ]

    search_results = pd.concat(
        [title_matches, author_matches]
    ).drop_duplicates(subset=["ISBN"]).head(50)

    if search_results.empty:

        st.info("No matching books found. Try another title or author.")

    else:

        isbn_options = search_results["ISBN"].tolist()

        book_labels = {
            row["ISBN"]: (
                f"{row['Book-Title']} — {row['Book-Author']}"
            )
            for _, row in search_results.iterrows()
        }

        selected_isbn = st.selectbox(
            "Select a book",
            options=isbn_options,
            format_func=lambda isbn: book_labels.get(
                isbn, isbn
            ),
            key="book_search_selection"
        )

        if st.button("➕ Add to Favourite Books"):

            if selected_isbn not in st.session_state.selected_books:

                st.session_state.selected_books.append(
                    selected_isbn
                )

                st.success("Book added to your favourites!")

                st.rerun()

            else:

                st.warning("This book is already in your favourites.")


# ==========================================
# DISPLAY SELECTED FAVOURITES
# ==========================================

st.subheader("❤️ Your Favourite Books")

if st.session_state.selected_books:

    for isbn in st.session_state.selected_books:

        col1, col2 = st.columns([5, 1])

        with col1:
            st.write("📖 " + get_book_title(isbn))

        with col2:

            if st.button(
                "❌",
                key=f"remove_{isbn}"
            ):

                st.session_state.selected_books.remove(isbn)
                st.rerun()

    if st.button("🗑️ Clear All Favourite Books"):

        st.session_state.selected_books = []
        st.rerun()

else:

    st.info(
        "No favourite books selected. "
        "You can still get popular recommendations below."
    )


st.divider()


# ==========================================
# SECTION 3: RECOMMENDATION BUTTON
# ==========================================

if st.button(
    "🎯 Recommend Books",
    type="primary",
    use_container_width=True
):

    if st.session_state.selected_books:

        st.subheader("📚 Personalized Recommendations")

        recommendations = recommend_books(
            st.session_state.selected_books,
            genre,
            min_rating,
            age_group,
            number_of_books
        )

        if recommendations.empty:

            st.warning(
                "No similar books matched your filters. "
                "Try changing the filters or selecting different favourites."
            )

        else:

            display_recommendations(recommendations)

    else:

        st.subheader("🔥 Popular Book Recommendations")

        recommendations = popular_recommendations(
            genre,
            min_rating,
            age_group,
            number_of_books
        )

        display_recommendations(recommendations)


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div style="text-align: center; padding: 15px 0;">
        <h4>📚 Book Recommendation System</h4>
        <p>Powered by Item-Based Collaborative Filtering</p>
        <p>Discover books that match your interests.</p>
    </div>
    """,
    unsafe_allow_html=True
)
