"""
Job market analytics and visualization.

Provides statistics and charts for understanding the job market.
"""

from collections import Counter

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .database import JobDatabase
from .models import JobPosting, MarketAnalytics


def compute_market_analytics(
    postings: list[JobPosting] | None = None,
    db: JobDatabase | None = None,
) -> MarketAnalytics:
    """
    Compute comprehensive market analytics.

    Args:
        postings: Optional list of postings. If None, loads from database.
        db: Optional database connection

    Returns:
        MarketAnalytics with aggregated statistics
    """
    if postings is None:
        if db is None:
            db = JobDatabase()
        postings = db.get_all_postings()

    total_jobs = len(postings)

    # Top skills
    all_skills: Counter = Counter()
    for posting in postings:
        for skill in posting.skills:
            all_skills[skill.lower()] += 1

    top_skills = [
        {"skill": skill.title(), "count": count, "percentage": round(count / total_jobs * 100, 1)}
        for skill, count in all_skills.most_common(20)
    ]

    # Roles by city
    location_counter: Counter = Counter()
    for posting in postings:
        location_counter[posting.location] += 1

    roles_by_city = [
        {"location": loc, "count": count} for loc, count in location_counter.most_common(10)
    ]

    # Salary ranges by role
    salary_data: dict[str, list[tuple[float, float]]] = {}
    for posting in postings:
        if posting.salary_min and posting.salary_max:
            role = posting.title
            if role not in salary_data:
                salary_data[role] = []
            salary_data[role].append((posting.salary_min, posting.salary_max))

    salary_ranges = []
    for role, salaries in salary_data.items():
        if len(salaries) >= 2:  # Only include roles with enough data
            avg_min = sum(s[0] for s in salaries) / len(salaries)
            avg_max = sum(s[1] for s in salaries) / len(salaries)
            salary_ranges.append(
                {
                    "role": role,
                    "avg_min": round(avg_min),
                    "avg_max": round(avg_max),
                    "count": len(salaries),
                }
            )

    salary_ranges.sort(key=lambda x: x["avg_max"], reverse=True)

    # Seniority distribution
    seniority_counter: Counter = Counter()
    for posting in postings:
        seniority_counter[posting.seniority] += 1

    return MarketAnalytics(
        total_jobs=total_jobs,
        top_skills=top_skills,
        roles_by_city=roles_by_city,
        salary_ranges=salary_ranges[:10],
        seniority_distribution=dict(seniority_counter),
    )


def create_skills_chart(analytics: MarketAnalytics) -> go.Figure:
    """Create a horizontal bar chart of top skills."""
    df = pd.DataFrame(analytics.top_skills)

    fig = px.bar(
        df.head(15),
        x="count",
        y="skill",
        orientation="h",
        title="Most In-Demand Skills",
        labels={"count": "Number of Jobs", "skill": "Skill"},
        color="count",
        color_continuous_scale="Blues",
    )

    fig.update_layout(
        yaxis={"categoryorder": "total ascending"},
        showlegend=False,
        height=500,
    )

    return fig


def create_location_chart(analytics: MarketAnalytics) -> go.Figure:
    """Create a pie chart of jobs by location."""
    df = pd.DataFrame(analytics.roles_by_city)

    fig = px.pie(
        df,
        values="count",
        names="location",
        title="Job Distribution by Location",
        hole=0.4,
    )

    fig.update_traces(textposition="inside", textinfo="percent+label")
    fig.update_layout(height=400)

    return fig


def create_salary_chart(analytics: MarketAnalytics) -> go.Figure:
    """Create a range chart of salaries by role."""
    if not analytics.salary_ranges:
        # Return empty figure with message
        fig = go.Figure()
        fig.add_annotation(
            text="No salary data available",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        fig.update_layout(title="Salary Ranges by Role")
        return fig

    df = pd.DataFrame(analytics.salary_ranges)

    fig = go.Figure()

    for _, row in df.iterrows():
        fig.add_trace(
            go.Bar(
                name=row["role"],
                x=[row["avg_max"] - row["avg_min"]],
                y=[row["role"]],
                orientation="h",
                base=row["avg_min"],
                text=f"{row['avg_min']:,.0f} - {row['avg_max']:,.0f} PLN",
                textposition="inside",
                marker_color="steelblue",
                showlegend=False,
            )
        )

    fig.update_layout(
        title="Salary Ranges by Role (PLN/month)",
        xaxis_title="Salary (PLN)",
        yaxis_title="Role",
        height=400,
        barmode="overlay",
    )

    return fig


def create_seniority_chart(analytics: MarketAnalytics) -> go.Figure:
    """Create a pie chart of seniority distribution."""
    labels = list(analytics.seniority_distribution.keys())
    values = list(analytics.seniority_distribution.values())

    # Custom colors for seniority levels
    colors = {
        "intern": "#90EE90",
        "junior": "#87CEEB",
        "mid": "#DDA0DD",
        "senior": "#FFB6C1",
    }

    fig = px.pie(
        values=values,
        names=labels,
        title="Jobs by Seniority Level",
        color=labels,
        color_discrete_map=colors,
    )

    fig.update_traces(textposition="inside", textinfo="percent+label")
    fig.update_layout(height=400)

    return fig


def create_skills_demand_treemap(analytics: MarketAnalytics) -> go.Figure:
    """Create a treemap of skills demand."""
    df = pd.DataFrame(analytics.top_skills[:20])

    fig = px.treemap(
        df,
        path=["skill"],
        values="count",
        title="Skills Demand Overview",
        color="percentage",
        color_continuous_scale="RdYlGn",
    )

    fig.update_layout(height=500)

    return fig


def get_skill_trends(
    postings: list[JobPosting],
    top_n: int = 10,
) -> pd.DataFrame:
    """
    Analyze skill trends over time (if date data available).

    Returns DataFrame with skill counts by period.
    """
    # Filter postings with dates
    dated_postings = [p for p in postings if p.posted_date]

    if not dated_postings:
        # Return basic skill counts
        all_skills: Counter = Counter()
        for posting in postings:
            for skill in posting.skills:
                all_skills[skill.lower()] += 1

        return pd.DataFrame(
            [
                {"skill": skill.title(), "count": count}
                for skill, count in all_skills.most_common(top_n)
            ]
        )

    # Group by month if dates available
    data = []
    for posting in dated_postings:
        month = posting.posted_date.strftime("%Y-%m")
        for skill in posting.skills:
            data.append({"month": month, "skill": skill.lower()})

    df = pd.DataFrame(data)
    trend_df = df.groupby(["month", "skill"]).size().reset_index(name="count")

    # Get top skills
    top_skills = df["skill"].value_counts().head(top_n).index.tolist()
    trend_df = trend_df[trend_df["skill"].isin(top_skills)]

    return trend_df


def generate_analytics_summary(analytics: MarketAnalytics) -> str:
    """Generate a text summary of market analytics."""
    summary_parts = [
        f"**Job Market Overview** (Based on {analytics.total_jobs} postings)\n",
    ]

    # Top skills
    if analytics.top_skills:
        top_3 = analytics.top_skills[:3]
        skills_str = ", ".join(f"{s['skill']} ({s['percentage']}%)" for s in top_3)
        summary_parts.append(f"**Most Requested Skills:** {skills_str}")

    # Top locations
    if analytics.roles_by_city:
        top_locs = analytics.roles_by_city[:3]
        locs_str = ", ".join(f"{loc['location']} ({loc['count']} jobs)" for loc in top_locs)
        summary_parts.append(f"**Top Locations:** {locs_str}")

    # Salary info
    if analytics.salary_ranges:
        avg_min = sum(s["avg_min"] for s in analytics.salary_ranges) / len(analytics.salary_ranges)
        avg_max = sum(s["avg_max"] for s in analytics.salary_ranges) / len(analytics.salary_ranges)
        summary_parts.append(f"**Average Salary Range:** {avg_min:,.0f} - {avg_max:,.0f} PLN/month")

    # Seniority
    if analytics.seniority_distribution:
        total = sum(analytics.seniority_distribution.values())
        junior_intern = analytics.seniority_distribution.get(
            "junior", 0
        ) + analytics.seniority_distribution.get("intern", 0)
        pct = (junior_intern / total) * 100 if total > 0 else 0
        summary_parts.append(
            f"**Entry-Level Opportunities:** {pct:.1f}% of jobs are junior/intern level"
        )

    return "\n\n".join(summary_parts)
