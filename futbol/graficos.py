"""Gráficos (plotly) y tablas auxiliares."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

# ======================================================
# 10. GRÁFICOS
# ======================================================
def plot_score_heatmap(probs, home_team, away_team):
    limit = 6
    cut = probs[:limit, :limit]
    fig = go.Figure(go.Heatmap(
        z=cut, x=[f"{away_team} {i}" for i in range(limit)], y=[f"{home_team} {i}" for i in range(limit)],
        colorscale="Viridis", text=np.round(cut * 100, 1), texttemplate="%{text}%", hoverongaps=False,
    ))
    fig.update_layout(title="🔥 Probabilidad de marcador exacto", xaxis_title=f"Goles {away_team}",
                      yaxis_title=f"Goles {home_team}", height=450, margin=dict(l=40, r=40, t=40, b=40))
    return fig


def calibration_figure(P_dict, y, bins=10, min_n=15):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Calibración perfecta",
                             line=dict(dash="dash", color="#888")))
    Y = np.eye(3)[y].ravel()
    edges = np.linspace(0, 1, bins + 1)
    for name, P in P_dict.items():
        p = np.asarray(P).ravel()
        idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
        xs, ys, ns = [], [], []
        for b in range(bins):
            m = idx == b
            if m.sum() >= min_n:
                xs.append(float(p[m].mean()))
                ys.append(float(Y[m].mean()))
                ns.append(int(m.sum()))
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers", name=name, text=ns,
                                 hovertemplate="Predicho %{x:.2f}<br>Real %{y:.2f}<br>n=%{text}<extra></extra>"))
    fig.update_layout(title="Curva de calibración (todas las clases 1X2)", xaxis_title="Probabilidad predicha",
                      yaxis_title="Frecuencia observada", height=420, margin=dict(l=40, r=20, t=40, b=40),
                      template="plotly_dark")
    return fig


def equity_figure(series, title, ytitle):
    fig = go.Figure()
    for name, ys in series.items():
        fig.add_trace(go.Scatter(y=list(ys), mode="lines", name=name))
    fig.update_layout(title=title, xaxis_title="Apuesta #", yaxis_title=ytitle, height=380,
                      margin=dict(l=40, r=20, t=40, b=40), template="plotly_dark")
    return fig


def get_last_5(df, team):
    team = str(team).strip()
    mask = (df["home"] == team) | (df["away"] == team)
    l5 = df[mask].sort_values(by="date", ascending=False).head(5).copy()
    if l5.empty:
        return pd.DataFrame(columns=["Sede", "Rival", "Score", "Tiros a puerta"])
    is_home = l5["home"] == team
    l5["Rival"] = np.where(is_home, l5["away"], l5["home"])
    l5["Score"] = l5["home_goals"].astype(int).astype(str) + "-" + l5["away_goals"].astype(int).astype(str)
    l5["Tiros a puerta"] = pd.Series(np.where(is_home, l5["sot_h"], l5["sot_a"]), index=l5.index).astype("Float64")
    l5["Sede"] = np.where(is_home, "🏠", "✈️")
    return l5[["Sede", "Rival", "Score", "Tiros a puerta"]]
