import streamlit as st

#page config
st.set_page_config(
    page_title="Board Game Tracker",
    layout="wide"
)

#header
st.title("Board Game Tracker")
st.markdown("Track - Analyze - Discover")

st.markdown("---")

#quick intro
st.markdown("""
Welcome to your personal board game tracking system!
            
 ***Features***
   - Get personalized game recommendations
   - Log your game sessions
   - View your gaming statistics
   - Track your performance over time
    
    **Use the sidebar to navigate between pages!**
""")

#quick stats (placeholder)
st.subheader("Platform Stats")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total games", "14")
with col2:
    st.metric("Total players", "0")
with col3:
    st.metric("Sessions logged", "0")
with col4:
    st.metric("Active this week", "0")

st.markdown("---")

#quick actions

st.subheader("Quick Actions")
col1, col2, col3 = st.columns(3)

with col1:
    if st.button("Log a session", use_container_width=True, type="primary"):
        st.switch_page("pages/2_log_session.py")

with col2:
    if st.button("Get recommendations", use_container_width=True):
        st.switch_page("pages/1_recommendations.py")

with col3:
    if st.button("View dashboard", use_container_width=True):
        st.switch_page("pages/3_dashboard.py")

st.markdown("---")
st.caption("New here? Log in your first game session!")
