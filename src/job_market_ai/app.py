"""
Streamlit web application for Job Market AI Assistant.

Provides an interactive interface for:
- Semantic search and RAG-based Q&A
- CV matching and skills gap analysis
- Market analytics and visualizations
"""

import streamlit as st

from .analytics import (
    compute_market_analytics,
    create_location_chart,
    create_salary_chart,
    create_seniority_chart,
    create_skills_chart,
    generate_analytics_summary,
)
from .cv_parser import parse_cv
from .database import JobDatabase
from .embeddings import EmbeddingService, JobVectorIndex
from .ingestion import ingest_sample_data
from .llm import FallbackProvider, get_llm_provider
from .matcher import JobMatcher
from .rag import RAGEngine


@st.cache_resource
def get_database() -> JobDatabase:
    """Get or create the database connection."""
    db = JobDatabase()
    if db.count_postings() == 0:
        with st.spinner("Loading sample data..."):
            ingest_sample_data(db)
    return db


@st.cache_resource
def get_vector_index(_db: JobDatabase) -> JobVectorIndex:
    """Get or create the vector index."""
    postings = _db.get_all_postings()
    embedding_service = EmbeddingService()
    vector_index = JobVectorIndex(embedding_service=embedding_service)

    with st.spinner("Building vector index..."):
        vector_index.index_postings(postings)

    return vector_index


@st.cache_resource
def get_rag_engine(_db: JobDatabase, _vector_index: JobVectorIndex) -> RAGEngine:
    """Get the RAG engine."""
    return RAGEngine(db=_db, vector_index=_vector_index)


def render_sidebar():
    """Render the sidebar with app info."""
    with st.sidebar:
        st.title("🎯 Job Market AI")
        st.markdown("---")

        st.markdown("""
        **About this tool:**

        This AI assistant helps you understand the junior/intern
        tech job market and how your skills match it.

        **Features:**
        - 🔍 Semantic job search
        - 💬 Ask questions about the market
        - 📄 CV matching & skill gaps
        - 📊 Market analytics
        """)

        st.markdown("---")

        # LLM status
        llm = get_llm_provider()
        if isinstance(llm, FallbackProvider):
            st.info("🔧 Running in fallback mode (no API key)")
        else:
            st.success("✅ LLM connected")

        # Database stats
        db = get_database()
        st.metric("Job Postings", db.count_postings())


def render_search_tab():
    """Render the Search/Ask tab."""
    st.header("🔍 Search & Ask")

    db = get_database()
    vector_index = get_vector_index(db)
    rag_engine = get_rag_engine(db, vector_index)

    # Search mode selector
    mode = st.radio(
        "Mode",
        ["Ask a Question", "Search Jobs"],
        horizontal=True,
    )

    if mode == "Ask a Question":
        st.markdown("""
        Ask questions about the job market. Examples:
        - *Which skills are most requested for junior data engineer roles?*
        - *What's the salary range for Python developers in Warsaw?*
        - *What are the most common requirements for internships?*
        """)

        query = st.text_input(
            "Your question:",
            placeholder="Which skills are most in demand for junior developers?",
        )

        if query:
            with st.spinner("Searching and generating answer..."):
                response = rag_engine.query(query)

            # Display answer
            st.markdown("### Answer")
            st.markdown(response.answer)

            if response.is_fallback:
                st.info("ℹ️ Using extractive fallback (no LLM API configured)")

            # Display sources
            if response.sources:
                st.markdown("### Sources")
                for i, job in enumerate(response.sources[:5], 1):
                    with st.expander(f"[{i}] {job.title} at {job.company}"):
                        st.markdown(f"**Location:** {job.location}")
                        st.markdown(f"**Seniority:** {job.seniority}")
                        st.markdown(f"**Skills:** {', '.join(job.skills[:10])}")
                        st.markdown(f"**Salary:** {job.salary_range_str()}")

    else:  # Search Jobs
        st.markdown("Search for jobs using natural language or keywords.")

        query = st.text_input(
            "Search query:",
            placeholder="Python developer with machine learning experience",
        )

        col1, col2 = st.columns(2)
        with col1:
            location_filter = st.selectbox(
                "Location",
                ["All", "Warsaw", "Kraków", "Wrocław", "Remote"],
            )
        with col2:
            seniority_filter = st.selectbox(
                "Seniority",
                ["All", "intern", "junior"],
            )

        if query:
            with st.spinner("Searching..."):
                results = vector_index.search(query, k=20)

            # Apply filters
            filtered = []
            for job, score in results:
                if location_filter != "All" and location_filter.lower() not in job.location.lower():
                    continue
                if seniority_filter != "All" and job.seniority != seniority_filter:
                    continue
                filtered.append((job, score))

            st.markdown(f"### Found {len(filtered)} matching jobs")

            for job, score in filtered[:10]:
                with st.expander(f"🎯 {job.title} at {job.company} (Score: {score:.2f})"):
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.markdown(f"**📍 Location:** {job.location}")
                    with col2:
                        st.markdown(f"**📊 Seniority:** {job.seniority}")
                    with col3:
                        st.markdown(f"**💰 Salary:** {job.salary_range_str()}")

                    st.markdown(f"**Skills:** {', '.join(job.skills)}")
                    st.markdown(f"**Description:** {job.description[:500]}...")


def render_cv_match_tab():
    """Render the CV Match tab."""
    st.header("📄 CV Matcher")

    st.markdown("""
    Upload your CV to find matching jobs and identify skill gaps.
    Supported formats: PDF or plain text.
    """)

    db = get_database()
    vector_index = get_vector_index(db)

    # CV input options
    input_method = st.radio(
        "Input method",
        ["Upload PDF", "Paste text"],
        horizontal=True,
    )

    cv_content = None

    if input_method == "Upload PDF":
        uploaded_file = st.file_uploader("Upload your CV (PDF)", type=["pdf"])
        if uploaded_file:
            cv_content = uploaded_file.read()
    else:
        cv_text = st.text_area(
            "Paste your CV content",
            height=300,
            placeholder="Paste your CV content here...",
        )
        if cv_text:
            cv_content = cv_text

    if cv_content and st.button("Analyze CV", type="primary"):
        with st.spinner("Analyzing your CV..."):
            # Parse CV
            cv_data = parse_cv(cv_content)

            # Create matcher
            matcher = JobMatcher(
                db=db,
                vector_index=vector_index,
                embedding_service=EmbeddingService(),
            )

            # Get matches
            matches = matcher.match_cv(cv_data, top_k=10)

            # Get skill gaps
            postings = db.get_all_postings()
            gap_report = matcher.analyze_skill_gaps(cv_data, postings)

        # Display extracted skills
        st.markdown("### Your Skills")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Technical Skills:**")
            for skill in cv_data.skills.technical_skills[:10]:
                st.markdown(f"- {skill}")
        with col2:
            st.markdown("**Tools & Technologies:**")
            for skill in cv_data.skills.tools[:10]:
                st.markdown(f"- {skill}")

        # Display top matches
        st.markdown("### Top Matching Jobs")
        for _i, match in enumerate(matches[:5], 1):
            if match.overall_score > 0.7:
                score_color = "🟢"
            elif match.overall_score > 0.5:
                score_color = "🟡"
            else:
                score_color = "🔴"

            with st.expander(
                f"{score_color} {match.job.title} at {match.job.company} "
                f"(Match: {match.overall_score:.0%})"
            ):
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown(f"**Location:** {match.job.location}")
                    st.markdown(f"**Salary:** {match.job.salary_range_str()}")
                with col2:
                    st.markdown(f"**Skill Match:** {match.skill_match_score:.0%}")
                    st.markdown(f"**Semantic Match:** {match.semantic_similarity:.0%}")

                if match.matched_skills:
                    st.success(f"✅ Matched skills: {', '.join(match.matched_skills[:5])}")
                if match.missing_skills:
                    st.warning(f"⚠️ Missing skills: {', '.join(match.missing_skills[:5])}")

                st.markdown(f"_{match.explanation}_")

        # Display skill gaps
        st.markdown("### Skills Gap Analysis")
        st.markdown(gap_report.summary)

        if gap_report.missing_skills:
            st.markdown("**Priority Skills to Learn:**")

            for gap in gap_report.missing_skills[:10]:
                if gap.priority == "high":
                    priority_icon = "🔴"
                elif gap.priority == "medium":
                    priority_icon = "🟡"
                else:
                    priority_icon = "🟢"
                demand_pct = gap.demand_percentage
                st.markdown(
                    f"{priority_icon} **{gap.skill}** - "
                    f"Required in {demand_pct:.0f}% of jobs ({gap.demand_count} postings)"
                )

        if gap_report.recommendations:
            st.markdown("### Recommendations")
            for rec in gap_report.recommendations:
                st.info(rec)


def render_analytics_tab():
    """Render the Market Analytics tab."""
    st.header("📊 Market Analytics")

    db = get_database()
    postings = db.get_all_postings()

    with st.spinner("Computing analytics..."):
        analytics = compute_market_analytics(postings=postings)

    # Summary
    st.markdown(generate_analytics_summary(analytics))

    st.markdown("---")

    # Charts in columns
    col1, col2 = st.columns(2)

    with col1:
        st.plotly_chart(
            create_skills_chart(analytics),
            use_container_width=True,
        )

    with col2:
        st.plotly_chart(
            create_location_chart(analytics),
            use_container_width=True,
        )

    col3, col4 = st.columns(2)

    with col3:
        st.plotly_chart(
            create_salary_chart(analytics),
            use_container_width=True,
        )

    with col4:
        st.plotly_chart(
            create_seniority_chart(analytics),
            use_container_width=True,
        )

    # Detailed tables
    st.markdown("### Detailed Statistics")

    tab1, tab2, tab3 = st.tabs(["Skills", "Locations", "Salaries"])

    with tab1:
        skill_df = db.get_skill_statistics()
        st.dataframe(skill_df.head(20), use_container_width=True)

    with tab2:
        location_df = db.get_location_statistics()
        st.dataframe(location_df, use_container_width=True)

    with tab3:
        salary_df = db.get_salary_statistics()
        st.dataframe(salary_df, use_container_width=True)


def main():
    """Main application entry point."""
    st.set_page_config(
        page_title="Job Market AI Assistant",
        page_icon="🎯",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    render_sidebar()

    # Main tabs
    tab1, tab2, tab3 = st.tabs(
        [
            "🔍 Search / Ask",
            "📄 CV Match",
            "📊 Market Analytics",
        ]
    )

    with tab1:
        render_search_tab()

    with tab2:
        render_cv_match_tab()

    with tab3:
        render_analytics_tab()


if __name__ == "__main__":
    main()
