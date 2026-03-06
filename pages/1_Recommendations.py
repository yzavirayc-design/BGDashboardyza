import streamlit as st

# Page config
st.set_page_config(page_title="Recommendations")

# Title
st.title("Game Recommendations")

# NO login for now
st.subheader(" Enter Your Name")
player_name = st.text_input(
    "Player name:",
    placeholder="e.g., Alice"
)

if player_name:
    st.success(f"Welcome, {player_name}!")
    
    # TODO: Add quiz here later
    st.info("Quiz coming soon...")
    
else:
    st.warning("Please enter your name to continue")