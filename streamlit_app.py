import streamlit as st
import asyncio
import pickle
import pandas as pd
import os
import json
import difflib
from openai import OpenAI
from dotenv import load_dotenv
from streamlit_extras.stoggle import stoggle
from processing import preprocess
from processing import display

# --- 1. CONFIGURATION ---
load_dotenv()

try:
    client = OpenAI(
        base_url="https://api.groq.com/openai/v1",
        api_key=os.getenv("GROQ_API_KEY")
    )
except Exception:
    client = None

st.set_page_config(
    page_title="Movie Recommender",
    page_icon="assets/favicon.png",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Ensure files exist before running
display.check_and_build_files()

# --- 2. DATA LOADING ---
@st.cache_resource
def load_data():
    # Load Main Data
    pickle_file_path = r'Files/new_df_dict.pkl'
    with open(pickle_file_path, 'rb') as pickle_file:
        loaded_dict = pickle.load(pickle_file)
    new_df = pd.DataFrame.from_dict(loaded_dict)

    # Load Similarity Matrices
    sim_paths = {
        'General (Tags)': r'Files/similarity_tags_tags.pkl',
        'Genre': r'Files/similarity_tags_genres.pkl',
        'Cast': r'Files/similarity_tags_tcast.pkl',
        'Production Company': r'Files/similarity_tags_tprduction_comp.pkl',
        'Keywords': r'Files/similarity_tags_keywords.pkl',
        'Director': r'Files/similarity_tags_tcrew.pkl',
    }
    
    loaded_sims = {}
    for key, path in sim_paths.items():
        with open(path, 'rb') as f:
            loaded_sims[key] = pickle.load(f)

    # Load Actor Index
    actor_map = {}
    if os.path.exists(r'Files/actor_movies.pkl'):
        with open(r'Files/actor_movies.pkl', 'rb') as f:
            actor_map = pickle.load(f)

    movie_stats = {}
    if os.path.exists(r'Files/movies2_dict.pkl'):
        with open(r'Files/movies2_dict.pkl', 'rb') as f:
            movies2 = pd.DataFrame.from_dict(pickle.load(f))
        movies2 = movies2.sort_values('popularity', ascending=False).drop_duplicates('title')
        movie_stats = movies2.set_index('title')[['popularity', 'vote_average', 'vote_count']].to_dict('index')

    return new_df, loaded_sims, actor_map, movie_stats

new_df, similarity_matrices, actor_map, movie_stats = load_data()

THEME_SEARCHES = {
    "Horror": {
        "triggers": [
            "scary", "scarry", "scarey", "horror", "haunted", "ghost", "ghosts", "creepy",
            "terrifying", "frightening", "spooky", "paranormal", "supernatural",
            "demon", "demons", "zombie", "zombies", "slasher", "killer"
        ],
        "genres": ["horror"],
        "keywords": [
            "horror", "haunt", "ghost", "supernatural", "paranormal", "demon",
            "monster", "vampire", "zombie", "slasher", "killer", "murder",
            "nightmare", "evil", "fear", "death", "curse", "terror"
        ],
    }
}

# --- 3. STYLING & BACKGROUND ---
def set_background_and_style(poster_url=None):
    if poster_url and "via.placeholder" not in poster_url:
        bg_image_style = f"""
            background-image: linear-gradient(rgba(0, 0, 0, 0.6), rgba(0, 0, 0, 0.6)), url("{poster_url}");
            background-size: cover;
            background-position: center; 
            background-attachment: fixed;
        """
    else:
        bg_image_style = """
            background-image: linear-gradient(to bottom right, #0f0c29, #302b63, #24243e);
            background-size: cover;
        """

    st.markdown(f"""
    <style>
    /* 1. IMPORT ICEBERG FONT */
    @import url('https://fonts.googleapis.com/css2?family=Iceberg&display=swap');

    #MainMenu {{visibility: hidden;}}
    footer {{visibility: hidden;}}
    header {{visibility: hidden;}}

    .stApp {{
        {bg_image_style}
        background-repeat: no-repeat !important;
        position: fixed !important;
        top: 0 !important;
        left: 0 !important;
        width: 100% !important;
        height: 100% !important;
        min-height: 100vh !important;
        overflow-y: auto !important;
        z-index: 1 !important;
    }}

    .stApp::before {{
        content: "";
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        display: block;
        background: transparent;
        z-index: 0;
        opacity: 0.5;
        pointer-events: none;
    }}

    div.block-container {{
        background-color: transparent !important;
        box-shadow: none !important;
        border: none !important;
        padding-top: 1rem;
    }}

    /* 2. TITLE - Now using Iceberg */
    .title-text {{
        font-family: "Iceberg", sans-serif !important;
        font-size: 60px !important;
        font-weight: 400 !important;
        color: #FFFFFF !important;
        text-align: center !important;
        margin-bottom: 25px;
        text-shadow: 0px 4px 10px rgba(0,0,0,0.8);
        letter-spacing: 2px;
    }}
    
    h1, h2, h3, h4, h5, h6, p, span, div {{
        color: #FFFFFF !important;
        text-shadow: 0px 2px 4px rgba(0,0,0,0.8);
    }}

    div[data-baseweb="select"] > div {{
        background-color: rgba(255, 255, 255, 0.15) !important;
        backdrop-filter: blur(8px);
        border: 1px solid rgba(255, 255, 255, 0.2) !important;
        color: white !important;
        font-family: "Iceberg", sans-serif !important; 
    }}
    
    .stImage img {{
        transition: transform 0.3s ease;
        border-radius: 12px;
        box-shadow: 0 8px 20px rgba(0,0,0,0.5);
    }}
    .stImage img:hover {{
        transform: scale(1.03);
        box-shadow: 0 12px 30px rgba(0,0,0,0.7);
        border: 2px solid rgba(255,255,255,0.4);
    }}

    /* 3. BUTTONS - Iceberg + Removed Custom Colors */
    .stButton button {{
        font-family: "Iceberg", sans-serif !important;
        /* Custom blue background lines REMOVED as requested */
        
        border-radius: 12px;
        font-weight: 400;
        letter-spacing: 1px;
        height: 3rem;
        font-size: 18px; 
        border: none;
        transition: all 0.3s ease;
        box-shadow: 0 4px 10px rgba(0,0,0,0.3);
    }}
    
    .stButton button:hover {{
        transform: translateY(-2px);
        box-shadow: 0 6px 15px rgba(0,0,0,0.4);
    }}
    
    .stTextInput > div > div {{
        background-color: rgba(255, 255, 255, 0.2);
        color: white;
        border-radius: 8px;
        border: 1px solid rgba(255, 255, 255, 0.3);
        font-family: "Iceberg", sans-serif !important;
    }}

    .match-score {{
        background-color: #2e7d32;
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: bold;
        font-size: 0.85rem;
        box-shadow: 0 2px 5px rgba(0,0,0,0.4);
        text-shadow: none !important;
        font-family: "Iceberg", sans-serif !important;
    }}
    </style>
    """, unsafe_allow_html=True)
# --- 4. LOGIC FUNCTIONS ---
def perform_recommendation(movie_name, basis_name):
    # --- SAFETY CHECK: If AI invents a basis, default to General ---
    if basis_name not in similarity_matrices:
        basis_name = 'General (Tags)'
    # ---------------------------------------------------------------

    basis_map = {
        'General (Tags)': "are similar to",
        'Genre': "share genres with",
        'Cast': "share cast with",
        'Production Company': "are from the same studio as",
        'Keywords': "have matching keywords with",
        'Director': "are directed by the same director as",
    }
    st.session_state['search_movie'] = movie_name
    st.session_state['search_basis'] = basis_name
    st.session_state['view_state'] = 'recommend'
    st.session_state['detail_movie'] = None
    
    selected_matrix = similarity_matrices[basis_name]
    rec_names, rec_ids = preprocess.recommend(new_df, movie_name, selected_matrix)
    rec_posters = asyncio.run(preprocess.fetch_posters_async(rec_ids))
    
    try:
        source_idx = new_df[new_df['title'] == movie_name].index[0]
        scores = []
        for r_name in rec_names:
            rec_idx = new_df[new_df['title'] == r_name].index[0]
            raw_score = selected_matrix[source_idx][rec_idx]
            scores.append(f"{int(raw_score * 100)}%")
    except Exception:
        scores = ["N/A"] * len(rec_names)

    st.session_state['cached_movies'] = rec_names
    st.session_state['cached_posters'] = rec_posters
    st.session_state['cached_scores'] = scores
    st.session_state['cached_basis_str'] = basis_map.get(basis_name, "are similar to")
    st.session_state['cached_heading'] = None

def detect_theme_query(user_text):
    text = user_text.lower()
    for theme_name, config in THEME_SEARCHES.items():
        if any(trigger in text for trigger in config["triggers"]):
            return theme_name, config
    return None, None

def perform_theme_lookup(theme_name, config):
    ranked_movies = []

    for _, row in new_df.iterrows():
        genres = str(row.get('genres', '')).lower()
        keywords = str(row.get('keywords', '')).lower()
        tags = str(row.get('tags', '')).lower()

        genre_hits = sum(1 for term in config["genres"] if term in genres)
        if not genre_hits:
            continue

        keyword_hits = sum(1 for term in config["keywords"] if term in keywords or term in tags)
        score = 80 + min(keyword_hits * 4, 20)
        stats = movie_stats.get(row['title'], {})
        popularity = float(stats.get('popularity') or 0)
        vote_average = float(stats.get('vote_average') or 0)
        ranked_movies.append((score, popularity, vote_average, row['title'], row['movie_id']))

    ranked_movies = sorted(ranked_movies, reverse=True)[:10]
    rec_names = [movie[3] for movie in ranked_movies]
    rec_ids = [movie[4] for movie in ranked_movies]
    posters = asyncio.run(preprocess.fetch_posters_async(rec_ids))

    st.session_state['search_basis'] = 'Genre'
    st.session_state['view_state'] = 'recommend'
    st.session_state['detail_movie'] = None
    st.session_state['cached_movies'] = rec_names
    st.session_state['cached_posters'] = posters
    st.session_state['cached_scores'] = [f"{movie[0]}%" for movie in ranked_movies]
    st.session_state['cached_basis_str'] = f"match the **{theme_name}** theme"
    st.session_state['cached_heading'] = f"{theme_name} movies"

    return bool(rec_names)

def perform_actor_lookup(actor_name):
    key = actor_name.lower().strip()
    matches = difflib.get_close_matches(key, actor_map.keys(), n=1, cutoff=0.6)
    
    if not matches:
        return False, None
        
    real_actor_name = matches[0]
    movies_list = actor_map[real_actor_name]
    valid_movies = [m for m in movies_list if m in new_df['title'].values]
    valid_movies = valid_movies[:10]
    
    valid_ids = []
    for m in valid_movies:
        valid_ids.append(new_df[new_df['title'] == m].iloc[0]['movie_id'])
        
    posters = asyncio.run(preprocess.fetch_posters_async(valid_ids))
    
    st.session_state['cached_movies'] = valid_movies
    st.session_state['cached_posters'] = posters
    st.session_state['cached_scores'] = [] # Direct lookup has no % score
    st.session_state['cached_basis_str'] = f"star **{real_actor_name.title()}**"
    st.session_state['cached_heading'] = None
    st.session_state['view_state'] = 'recommend'
    
    return True, real_actor_name.title()

def get_gpt_decision(user_text):
    # We explicitly tell it the ONLY allowed values for basis
    prompt = f"""
    Analyze request: "{user_text}"
    
    1. ACTOR SEARCH: User specifically asks for an actor's movies.
       Output: {{ "actor": "Name" }}
       
    2. MOVIE SEARCH: User asks for movies similar to a specific title.
       Output: {{ "movie": "Title", "basis": "General (Tags)" }}
       
    3. THEME/GENRE: User asks for a category (e.g., "adult", "mind blowing").
       Action: Identify a POPULAR movie from TMDB 5000 that fits.
       Output: {{ "movie": "Inception", "basis": "General (Tags)" }} 

    For scary/horror/haunted/ghost/paranormal requests, prefer a well-known horror seed
    from TMDB 5000 and use basis "Genre".

    CRITICAL: 'basis' MUST be one of: ['General (Tags)', 'Genre', 'Cast', 'Keywords', 'Director'].
    Return ONLY JSON.
    """
    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": "Output valid JSON only."},
                {"role": "user", "content": prompt}
            ],
            response_format={"type": "json_object"}
        )
        return json.loads(response.choices[0].message.content)
    except Exception:
        return None

def find_closest_title(suggested_title, all_titles):
    matches = difflib.get_close_matches(suggested_title, all_titles, n=1, cutoff=0.4)
    return matches[0] if matches else None

# --- 5. SESSION STATE ---
if 'view_state' not in st.session_state: st.session_state['view_state'] = 'idle'
if 'search_movie' not in st.session_state: st.session_state['search_movie'] = new_df['title'].iloc[0]
if 'search_basis' not in st.session_state: st.session_state['search_basis'] = 'General (Tags)'
if 'detail_movie' not in st.session_state: st.session_state['detail_movie'] = None
if 'cached_movies' not in st.session_state: st.session_state['cached_movies'] = []
if 'cached_posters' not in st.session_state: st.session_state['cached_posters'] = []
if 'cached_scores' not in st.session_state: st.session_state['cached_scores'] = []
if 'cached_basis_str' not in st.session_state: st.session_state['cached_basis_str'] = ""
if 'cached_heading' not in st.session_state: st.session_state['cached_heading'] = None
if 'show_ai_box' not in st.session_state: st.session_state['show_ai_box'] = False

# --- 6. RENDER FUNCTIONS ---
def render_recommendations():
    movies = st.session_state['cached_movies']
    posters = st.session_state['cached_posters']
    scores = st.session_state['cached_scores']
    
    if not movies:
        return
        
    if st.session_state.get('cached_heading'):
        st.markdown(f"### {st.session_state['cached_heading']}")
    elif "star" in st.session_state['cached_basis_str']:
        st.markdown(f"### Movies starring {st.session_state['cached_basis_str'].replace('star', '').strip()}")
    else:
        st.markdown(f"### Results for *{st.session_state['search_movie']}*")
    
    for i in range(0, len(movies), 5):
        cols = st.columns(5)
        for j in range(5):
            idx = i + j
            if idx < len(movies):
                with cols[j]:
                    st.image(posters[idx], width="stretch")
                    
                    if idx < len(scores) and scores[idx]:
                        st.markdown(f"<div style='text-align:center; margin-bottom:5px;'><span class='match-score'>{scores[idx]} Match</span></div>", unsafe_allow_html=True)
                        
                    if st.button(f"Details", key=f"rec_{idx}", use_container_width=True):
                        st.session_state['detail_movie'] = movies[idx]
                        st.session_state['view_state'] = 'describe'
                        st.rerun()

def render_description():
    target_movie = st.session_state['detail_movie']
    
    if st.button("← Back to Results"):
        st.session_state['view_state'] = 'recommend'
        st.session_state['detail_movie'] = None
        st.rerun()

    with st.spinner('Loading details...'):
        info = preprocess.get_details(target_movie)

    with st.container():
        # Large Poster
        col1, col2 = st.columns([1.1, 2], gap="medium")
        
        with col1:
            st.image(info[0], width="stretch")
        
        with col2:
            st.markdown(f"## {target_movie}")
            
            c1, c2, c3 = st.columns(3)
            c1.metric("Rating", f"{info[8]}/10")
            c2.metric("Votes", info[9])
            c3.metric("Runtime", f"{info[6]} min")
            
            st.write("#### Overview")
            st.info(info[3])

            st.write("#### Key Info")
            d1, d2 = st.columns(2)
            d1.text(f"Release: {info[4]}")
            d1.text(f"Budget: ${info[1]:,}")
            
            d2.text(f"Genres: {', '.join(info[2])}")
            if info[12]:
                d2.text(f"Director: {info[12][0]}")
            
            # Context
            if target_movie in st.session_state['cached_movies']:
                reason = st.session_state['cached_basis_str']
                if "star" in reason:
                    st.markdown("---")
                    st.caption(f"💡 Showing this because it stars **{reason.replace('star', '').replace('**','').strip()}**.")
                else:
                    src = st.session_state['search_movie']
                    st.markdown("---")
                    st.caption(f"💡 Recommended because they **{reason}** *{src}*.")

    st.markdown("---")
    st.subheader("Top Cast")
    cast_data = asyncio.run(preprocess.fetch_cast_details_async(info[14][:5]))
    cc = st.columns(5)
    for i, (url, bio) in enumerate(cast_data):
        with cc[i]:
            st.image(url, width="stretch")
            stoggle("Bio", bio)

# --- 7. MAIN APP ---
def main():
    st.markdown('<p class="title-text">🎬✨ Smart Movie Recommender</p>', unsafe_allow_html=True)
    
    # --- ROW 1: INPUTS ---
    c_sel_mov, c_sel_bas = st.columns([2, 1])
    
    with c_sel_mov:
        try:
            idx = list(new_df['title'].values).index(st.session_state['search_movie'])
        except ValueError:
            idx = 0
        selected_movie = st.selectbox("Select Movie", new_df['title'].values, index=idx)
        if selected_movie != st.session_state['search_movie']:
            st.session_state['search_movie'] = selected_movie

    with c_sel_bas:
        options = ['General (Tags)', 'Genre', 'Cast', 'Production Company', 'Keywords', 'Director']
        try:
            b_idx = options.index(st.session_state['search_basis'])
        except ValueError:
            b_idx = 0
        basis = st.selectbox("Basis", options, index=b_idx)
        st.session_state['search_basis'] = basis

    # --- ROW 2: ACTIONS ---
    # Try using vertical_alignment="bottom" for perfect alignment if Streamlit version supports it
    try:
        # The '10' is empty space that pushes the buttons closer together
        b1, b2, b3, _ = st.columns([1.5, 1.5, 2, 10], vertical_alignment="bottom")
    except TypeError:
        # Fallback for older streamlit versions
        # The '10' is empty space that pushes the buttons closer together
        b1, b2, b3, _ = st.columns([1.5, 1.5, 2, 10], vertical_alignment="bottom")

    with b1:
        if st.button("🚀Recommend", type="primary"):
            perform_recommendation(selected_movie, basis)
            st.rerun()
            
    with b2:
        if st.button("ℹ️ VIEW INFO"):
            st.session_state['view_state'] = 'describe'
            st.session_state['detail_movie'] = selected_movie
            st.rerun()

    with b3:
        # Toggle AI Mode
        ai_active = st.toggle("✨ AI Mode", value=st.session_state['show_ai_box'])
        st.session_state['show_ai_box'] = ai_active

    # --- AI BOX (Conditional) ---
    if st.session_state['show_ai_box']:
        with st.container():
            st.write("") # Spacer
            user_text_input = st.chat_input("🤖 Ask AI (e.g. 'Tom Cruise movies', 'Scary stuff', 'Like Inception')")

            if user_text_input:
                with st.status("🧠 AI is thinking...", expanded=True) as status_box:
                    theme_name, theme_config = detect_theme_query(user_text_input)
                    if theme_name and perform_theme_lookup(theme_name, theme_config):
                        status_box.update(label=f"Found {theme_name.lower()} movies", state="complete", expanded=False)
                        st.rerun()
                    elif not os.getenv("GROQ_API_KEY"):
                        st.error("Missing API Key")
                    else:
                        decision = get_gpt_decision(user_text_input)
                        
                        # CASE 1: ACTOR
                        if decision and decision.get('actor'):
                            actor_query = decision['actor']
                            success, real_name = perform_actor_lookup(actor_query)
                            if success:
                                status_box.update(label=f"✅ Found actor: {real_name}", state="complete", expanded=False)
                                st.rerun()
                            else:
                                status_box.update(label=f"❌ Couldn't find actor '{actor_query}'", state="error")
                        
                        # CASE 2: MOVIE / GENRE
                        elif decision and decision.get('movie'):
                            mov = decision['movie']
                            bas = decision.get('basis', 'General (Tags)')
                            real_match = find_closest_title(mov, new_df['title'].values)
                            
                            if real_match:
                                status_box.update(label=f"✅ Found movie: {real_match}", state="complete", expanded=False)
                                perform_recommendation(real_match, bas)
                                st.rerun()
                            else:
                                status_box.update(label=f"❌ '{mov}' not in database.", state="error")
                        else:
                            status_box.update(label="❓ Couldn't understand request.", state="error")

    # Background Logic
    try:
        if st.session_state['view_state'] == 'describe':
             row = new_df[new_df['title'] == st.session_state['detail_movie']]
        elif st.session_state['view_state'] == 'recommend' and st.session_state['cached_movies']:
             row = new_df[new_df['title'] == st.session_state['cached_movies'][0]]
        else:
             row = new_df[new_df['title'] == selected_movie]

        if not row.empty:
            poster = preprocess.fetch_posters(row.iloc[0]['movie_id'])
            set_background_and_style(poster)
        else:
            set_background_and_style(None)
    except Exception:
        set_background_and_style(None)

    # Render
    st.write("")
    st.divider() # Separation line
    if st.session_state['view_state'] == 'recommend':
        render_recommendations()
    elif st.session_state['view_state'] == 'describe':
        render_description()

if __name__ == '__main__':
    main()
