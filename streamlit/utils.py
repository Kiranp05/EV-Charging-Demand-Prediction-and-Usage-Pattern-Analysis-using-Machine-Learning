
import plotly.express as px


# ==========================================
# BAR CHART
# ==========================================

def create_bar_chart(
    df,
    x,
    y,
    title,
    color=None
):

    fig = px.bar(
        df,
        x=x,
        y=y,
        color=color,
        title=title,
        text_auto=".2s"
    )

    fig.update_layout(
        template="plotly_white",
        xaxis_title=x,
        yaxis_title=y,
        hovermode="x unified"
    )

    return fig


# ==========================================
# LINE CHART
# ==========================================

def create_line_chart(
    df,
    x,
    y,
    title
):

    fig = px.line(
        df,
        x=x,
        y=y,
        title=title,
        markers=True
    )

    fig.update_layout(
        template="plotly_white",
        xaxis_title=x,
        yaxis_title=y,
        hovermode="x unified"
    )

    return fig


# ==========================================
# PIE CHART
# ==========================================

def create_pie_chart(
    df,
    names,
    values,
    title
):

    fig = px.pie(
        df,
        names=names,
        values=values,
        title=title,
        hole=0.4
    )

    fig.update_layout(
        template="plotly_white"
    )

    return fig


# ==========================================
# HISTOGRAM
# ==========================================

def create_histogram(
    df,
    column,
    title
):

    fig = px.histogram(
        df,
        x=column,
        title=title,
        nbins=30
    )

    fig.update_layout(
        template="plotly_white",
        xaxis_title=column,
        yaxis_title="Frequency"
    )

    return fig
