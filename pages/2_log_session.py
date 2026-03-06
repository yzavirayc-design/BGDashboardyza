import streamlit as st

st.set_page_config(page_title="Log Session", page_icon="🎲")

st.title("Log Game Session")
st.markdown("Record your board game sessions")

st.markdown("---")

# no log in yet
player_name = st.text_input("Your name:", placeholder="e.g., Alice")

if player_name:
    # Game selection
    st.subheader("Session Details")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # TODO: Get game list from database later
        game_name = st.selectbox(
            "Game played:",
            ["Catan", "Pandemic", "7 Wonders", "Ticket to Ride", "Splendor"]
        )
        
        score = st.number_input(
            "Your score:",
            min_value=0,
            value=0,
            help="Leave as 0 if game doesn't use scores"
        )
    
    with col2:
        session_date = st.date_input("Date played:")
        
        is_winner = st.checkbox("I won this game! 🏆")
    
    st.markdown("---")
    
    # Save button
    if st.button("Save Session", type="primary", use_container_width=True):
        st.success(f"Session saved for {player_name}!")
        st.balloons()
        
        # Show what was saved
        with st.expander("Session Details"):
            st.write(f"**Player:** {player_name}")
            st.write(f"**Game:** {game_name}")
            st.write(f"**Score:** {score}")
            st.write(f"**Date:** {session_date}")
            st.write(f"**Winner:** {'Yes! 🏆' if is_winner else 'No'}")
        
        # TODO: Connect to database
        st.caption(" Database connection coming soon...")

else:
    st.info("^ Enter your name to log a session")