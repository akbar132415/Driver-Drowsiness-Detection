import streamlit as st


st.set_page_config(
    page_title="CSCS Vision Operations",
    page_icon="CS",
    layout="wide",
)

navigation = st.navigation(
    [
        st.Page(
            "monitoring_page.py",
            title="Monitoring",
            icon=":material/visibility:",
            default=True,
        ),
        st.Page(
            "usdot_page.py",
            title="USDOT",
            icon=":material/license:",
        ),
    ],
    position="top",
)
navigation.run()
