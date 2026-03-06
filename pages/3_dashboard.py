import streamlit as st
st.set_page_config(page_title="Dashboard", layout="Wide")

st.title("Your Gaming Dashboard")

player_name= st.text_input("Plater name:", placeholder= "e.g., Alice")

if player_name:
    st.success(f"Stats for: {player_name}")

    st.markdown("---")

    #stats overview

    st.subheader("Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="Games played:",
            value= "0"
            delta= "+0 this week"        
        )
    with col2:
        st.metric(
            label="Win rate",
            value="0%",
            delta="+0%"
        )
    with col3:
        st.metric(
            label="Total hours",
            value="0h",
            delta="+0h"
        )
    
    with col4:
        st.metric(
            label="Favorite game",
            value="N/A"
        )

    st. markdown("---")

    #placeholder charts
    st.subheader("Performance Trends")

    col1, col2 = st.columns(2)

    with col1:
        st.info("Win rate over time (coming soon)")

    with col2:
        st.info("Games by category (coming soon)")

    st.markdown("---")

    st.subheader("Recent Sessions")
    st.info("Session history (coming soon)")

    #to do: connect to database for real stats
    st.caption("Real stats coming soon when database is ready!")

else:
    st.info("^Enter your name to see your stats")