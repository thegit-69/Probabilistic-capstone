"""
Visualizations & Gaussian Distribution Engine for A/B Testing Framework.
Generates polished, executive-ready Light Theme charts:
1. Standard Normal Gaussian Distribution under H0 with Critical Rejection Regions.
2. Parameter Sampling Distributions with 95% Confidence Interval Bands.
3. Density and Box Plots for Session Time Outlier Diagnostics.
4. Segmented CTR & Retention Bar Charts with Value Annotations.
5. Daily Longitudinal Conversion Rate Trends.
"""

from typing import Dict, Any, Optional
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats


# Professional Clean Light UI Palette
COLOR_CONTROL = "#0284C7"      # Corporate Steel Blue
COLOR_VARIANT = "#7C3AED"      # High-Impact Violet / Purple (Winning Variant)
COLOR_REJECT = "#DC2626"       # Crimson Red
COLOR_ACCEPT = "#059669"       # Emerald Green
COLOR_ACCENT = "#D97706"       # Warm Amber
BG_CANVAS = "#FFFFFF"          # Pure White
GRID_COLOR = "#F1F5F9"         # Subtle Gridline
TEXT_MAIN = "#0F172A"          # Deep Slate 900
TEXT_MUTED = "#64748B"         # Slate 500


def plot_z_distribution_h0(prop_res: Dict[str, Any]) -> go.Figure:
    """
    Renders the Standard Normal (Gaussian) Distribution under H0 with:
    - Shaded Critical Rejection Regions (alpha / 2 on both tails).
    - Shaded Confidence Region (1 - alpha).
    - Observed Z-statistic vertical marker.
    """
    z_stat = prop_res.get("z_statistic", 0.0)
    alpha = prop_res.get("alpha", 0.05)
    z_crit = prop_res.get("z_critical", 1.96)
    is_sig = prop_res.get("is_significant", False)
    
    # Generate X grid for Standard Normal
    x_limit = max(4.0, min(8.0, abs(z_stat) + 1.5))
    x = np.linspace(-x_limit, x_limit, 1000)
    y = stats.norm.pdf(x, loc=0, scale=1)
    
    fig = go.Figure()
    
    # 1. Base Gaussian Curve
    fig.add_trace(go.Scatter(
        x=x, y=y,
        mode="lines",
        line=dict(color="#475569", width=2.5),
        name="Null Dist N(0, 1)",
        hoverinfo="skip"
    ))
    
    # 2. Left Rejection Region
    x_left = x[x <= -z_crit]
    y_left = stats.norm.pdf(x_left, 0, 1)
    if len(x_left) > 0:
        fig.add_trace(go.Scatter(
            x=np.concatenate(([x_left[0]], x_left, [x_left[-1]])),
            y=np.concatenate(([0], y_left, [0])),
            fill="toself",
            fillcolor="rgba(220, 38, 38, 0.20)",
            line=dict(color="rgba(220, 38, 38, 0.8)", width=1),
            name=f"Rejection (α/2 = {alpha/2:.3f})",
            hoverinfo="skip"
        ))
        
    # 3. Right Rejection Region
    x_right = x[x >= z_crit]
    y_right = stats.norm.pdf(x_right, 0, 1)
    if len(x_right) > 0:
        fig.add_trace(go.Scatter(
            x=np.concatenate(([x_right[0]], x_right, [x_right[-1]])),
            y=np.concatenate(([0], y_right, [0])),
            fill="toself",
            fillcolor="rgba(220, 38, 38, 0.20)",
            line=dict(color="rgba(220, 38, 38, 0.8)", width=1),
            name=f"Rejection (α/2 = {alpha/2:.3f})",
            hoverinfo="skip",
            showlegend=False
        ))
        
    # 4. Non-Rejection Region (1 - alpha)
    x_mid = x[(x >= -z_crit) & (x <= z_crit)]
    y_mid = stats.norm.pdf(x_mid, 0, 1)
    if len(x_mid) > 0:
        fig.add_trace(go.Scatter(
            x=np.concatenate(([x_mid[0]], x_mid, [x_mid[-1]])),
            y=np.concatenate(([0], y_mid, [0])),
            fill="toself",
            fillcolor="rgba(5, 150, 105, 0.10)",
            line=dict(color="rgba(5, 150, 105, 0.4)", width=1),
            name=f"Confidence Region ({100*(1-alpha):.0f}%)",
            hoverinfo="skip"
        ))
        
    # 5. Critical Value Boundary Lines
    fig.add_vline(x=-z_crit, line=dict(color=COLOR_REJECT, dash="dash", width=1.5),
                  annotation_text=f"-Z_crit ({-z_crit:.2f})", annotation_position="top left",
                  annotation_font=dict(color=COLOR_REJECT, size=11))
    fig.add_vline(x=z_crit, line=dict(color=COLOR_REJECT, dash="dash", width=1.5),
                  annotation_text=f"+Z_crit (+{z_crit:.2f})", annotation_position="top right",
                  annotation_font=dict(color=COLOR_REJECT, size=11))
                  
    # 6. Observed Z-Score Marker
    display_z = max(-x_limit + 0.2, min(x_limit - 0.2, z_stat))
    fig.add_vline(
        x=display_z,
        line=dict(color=COLOR_VARIANT, width=3, dash="solid"),
        annotation_text=f"Observed Z = {z_stat:.2f}",
        annotation_position="top",
        annotation_font=dict(color=COLOR_VARIANT, size=11, family="sans-serif")
    )
    
    fig.update_layout(
        xaxis=dict(title="Standard Normal Z-Score", gridcolor=GRID_COLOR, zerolinecolor="#CBD5E1", color=TEXT_MUTED),
        yaxis=dict(title="Probability Density", gridcolor=GRID_COLOR, color=TEXT_MUTED),
        paper_bgcolor=BG_CANVAS,
        plot_bgcolor=BG_CANVAS,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color=TEXT_MAIN, size=11)),
        margin=dict(l=30, r=30, t=35, b=35),
        height=320
    )
    return fig


def plot_sampling_distributions_comparison(
    prop_res: Dict[str, Any]
) -> go.Figure:
    """
    Renders overlaid Gaussian sampling distribution curves for Control vs Variant CTR.
    """
    p_c = prop_res.get("control_rate", 0.2)
    se_c = prop_res.get("control_se", 0.005)
    p_v = prop_res.get("variant_rate", 0.3)
    se_v = prop_res.get("variant_se", 0.005)
    
    min_x = max(0.0, min(p_c - 4 * se_c, p_v - 4 * se_v))
    max_x = min(1.0, max(p_c + 4 * se_c, p_v + 4 * se_v))
    
    x = np.linspace(min_x, max_x, 1000)
    y_c = stats.norm.pdf(x, loc=p_c, scale=se_c)
    y_v = stats.norm.pdf(x, loc=p_v, scale=se_v)
    
    fig = go.Figure()
    
    # Control Sampling Curve
    fig.add_trace(go.Scatter(
        x=x, y=y_c,
        mode="lines",
        line=dict(color=COLOR_CONTROL, width=2.5),
        name=f"Control ({p_c:.2%})",
        fill="tozeroy",
        fillcolor="rgba(2, 132, 199, 0.15)"
    ))
    
    # Variant Sampling Curve
    fig.add_trace(go.Scatter(
        x=x, y=y_v,
        mode="lines",
        line=dict(color=COLOR_VARIANT, width=2.5),
        name=f"Variant [Best] ({p_v:.2%})",
        fill="tozeroy",
        fillcolor="rgba(124, 58, 237, 0.18)"
    ))
    
    fig.add_vline(x=p_c, line=dict(color=COLOR_CONTROL, dash="dot", width=1.5),
                  annotation_text=f"Ctrl: {p_c:.2%}", annotation_position="top left",
                  annotation_font=dict(color=COLOR_CONTROL, size=11))
    fig.add_vline(x=p_v, line=dict(color=COLOR_VARIANT, dash="dot", width=1.5),
                  annotation_text=f"Var: {p_v:.2%}", annotation_position="top right",
                  annotation_font=dict(color=COLOR_VARIANT, size=11))
                  
    fig.update_layout(
        xaxis=dict(title="Conversion Rate (CTR)", tickformat=".1%", gridcolor=GRID_COLOR, color=TEXT_MUTED),
        yaxis=dict(title="Sampling Density", gridcolor=GRID_COLOR, color=TEXT_MUTED),
        paper_bgcolor=BG_CANVAS,
        plot_bgcolor=BG_CANVAS,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color=TEXT_MAIN, size=11)),
        margin=dict(l=30, r=30, t=35, b=35),
        height=320
    )
    return fig


def plot_session_time_distributions(
    df: pd.DataFrame,
    telemetry: Dict[str, Any]
) -> go.Figure:
    """
    Renders density / KDE curves for session watch time between Control and Variant.
    """
    ctrl_data = df[df['group_clean'] == 'Control']['session_time'].dropna()
    var_data = df[df['group_clean'] == 'Variant']['session_time'].dropna()
    
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Watch Duration Density (KDE)", "Duration Box Plots"),
        horizontal_spacing=0.1
    )
    
    max_pts = 10000
    c_sample = ctrl_data.sample(min(len(ctrl_data), max_pts), random_state=42)
    v_sample = var_data.sample(min(len(var_data), max_pts), random_state=42)
    
    c_hist, c_bins = np.histogram(c_sample, bins=40, density=True)
    v_hist, v_bins = np.histogram(v_sample, bins=40, density=True)
    
    c_x = 0.5 * (c_bins[:-1] + c_bins[1:])
    v_x = 0.5 * (v_bins[:-1] + v_bins[1:])
    
    fig.add_trace(go.Scatter(
        x=c_x, y=c_hist,
        mode="lines",
        line=dict(color=COLOR_CONTROL, width=2.5),
        name="Control UI",
        fill="tozeroy",
        fillcolor="rgba(2, 132, 199, 0.15)"
    ), row=1, col=1)
    
    fig.add_trace(go.Scatter(
        x=v_x, y=v_hist,
        mode="lines",
        line=dict(color=COLOR_VARIANT, width=2.5),
        name="Variant UI [Best]",
        fill="tozeroy",
        fillcolor="rgba(124, 58, 237, 0.15)"
    ), row=1, col=1)
    
    fig.add_trace(go.Box(
        y=c_sample,
        name="Control",
        marker_color=COLOR_CONTROL,
        boxmean=True,
        showlegend=False
    ), row=1, col=2)
    
    fig.add_trace(go.Box(
        y=v_sample,
        name="Variant [Best]",
        marker_color=COLOR_VARIANT,
        boxmean=True,
        showlegend=False
    ), row=1, col=2)
    
    fig.update_layout(
        paper_bgcolor=BG_CANVAS,
        plot_bgcolor=BG_CANVAS,
        font=dict(color=TEXT_MAIN),
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="left", x=0, font=dict(color=TEXT_MAIN, size=11)),
        margin=dict(l=30, r=30, t=40, b=35),
        height=320
    )
    fig.update_xaxes(title_text="Duration (Minutes)", gridcolor=GRID_COLOR, color=TEXT_MUTED, row=1, col=1)
    fig.update_yaxes(title_text="Density", gridcolor=GRID_COLOR, color=TEXT_MUTED, row=1, col=1)
    fig.update_xaxes(title_text="Group", gridcolor=GRID_COLOR, color=TEXT_MUTED, row=1, col=2)
    fig.update_yaxes(title_text="Minutes", gridcolor=GRID_COLOR, color=TEXT_MUTED, row=1, col=2)
    
    return fig


def plot_segmentation_performance(seg_df: pd.DataFrame, dimension_name: str) -> go.Figure:
    """
    Renders grouped bar chart for CTR by Segment with value labels.
    """
    if seg_df.empty:
        return go.Figure()
        
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=seg_df["Segment"],
        y=seg_df["Control CTR"],
        name="Control CTR",
        marker_color=COLOR_CONTROL,
        text=seg_df["Control CTR"].apply(lambda v: f"{v:.1%}"),
        textposition="outside",
        textfont=dict(size=11, color=TEXT_MAIN)
    ))
    
    fig.add_trace(go.Bar(
        x=seg_df["Segment"],
        y=seg_df["Variant CTR"],
        name="Variant CTR [Best]",
        marker_color=COLOR_VARIANT,
        text=seg_df["Variant CTR"].apply(lambda v: f"{v:.1%}"),
        textposition="outside",
        textfont=dict(size=11, color=TEXT_MAIN)
    ))
    
    fig.update_layout(
        barmode="group",
        xaxis=dict(title=dimension_name, gridcolor=GRID_COLOR, color=TEXT_MUTED),
        yaxis=dict(title="CTR", tickformat=".0%", gridcolor=GRID_COLOR, color=TEXT_MUTED),
        paper_bgcolor=BG_CANVAS,
        plot_bgcolor=BG_CANVAS,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color=TEXT_MAIN, size=11)),
        margin=dict(l=30, r=30, t=35, b=35),
        height=320
    )
    return fig


def plot_temporal_trends(df: pd.DataFrame) -> Optional[go.Figure]:
    """
    Renders daily conversion rate trends over time.
    """
    valid_dates = df.dropna(subset=['click_time_dt']).copy()
    if len(valid_dates) < 50:
        return None
        
    valid_dates['date'] = valid_dates['click_time_dt'].dt.date
    daily = valid_dates.groupby(['date', 'group_clean'])['click'].agg(['count', 'mean']).reset_index()
    
    c_daily = daily[daily['group_clean'] == 'Control']
    v_daily = daily[daily['group_clean'] == 'Variant']
    
    fig = go.Figure()
    
    if len(c_daily) > 0:
        fig.add_trace(go.Scatter(
            x=c_daily['date'], y=c_daily['mean'],
            mode="lines+markers",
            line=dict(color=COLOR_CONTROL, width=2.5),
            marker=dict(size=5),
            name="Control Daily CTR"
        ))
        
    if len(v_daily) > 0:
        fig.add_trace(go.Scatter(
            x=v_daily['date'], y=v_daily['mean'],
            mode="lines+markers",
            line=dict(color=COLOR_VARIANT, width=2.5),
            marker=dict(size=5),
            name="Variant Daily CTR [Best]"
        ))
        
    fig.update_layout(
        xaxis=dict(title="Date", gridcolor=GRID_COLOR, color=TEXT_MUTED),
        yaxis=dict(title="Conversion Rate (CTR)", tickformat=".1%", gridcolor=GRID_COLOR, color=TEXT_MUTED),
        paper_bgcolor=BG_CANVAS,
        plot_bgcolor=BG_CANVAS,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color=TEXT_MAIN, size=11)),
        margin=dict(l=30, r=30, t=35, b=35),
        height=320
    )
    return fig
