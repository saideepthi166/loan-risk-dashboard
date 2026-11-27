"""Step 4 - interactivity: filters, threshold and model choice update every chart."""
import plotly.express as px
import plotly.graph_objects as go
from dash import Input, Output, html
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score)

from .data import INC_MAX, df
from .models import AUC, IMP, MODELS, ROC, TEST_P, YTE

COL = {"Approved": "#0d9488", "Rejected": "#dc2626"}


def style(fig, title, h=330):
    fig.update_layout(title=dict(text=title, font=dict(size=14)), template="plotly_white", height=h,
                      margin=dict(l=45, r=20, t=50, b=40), legend_title_text="",
                      paper_bgcolor="rgba(0,0,0,0)")
    return fig


def kpi(value, label):
    return html.Div([html.Div(value, className="kpi-v"), html.Div(label, className="kpi-l")], className="card")


def approval(d, cols):
    return (d.groupby(cols)["Outcome"].apply(lambda s: 100 * (s == "Approved").mean())
            .reset_index(name="Approval %"))


def register(app):
    @app.callback(
        Output("kpis", "children"), Output("f1", "figure"), Output("f2", "figure"), Output("f3", "figure"),
        Output("f4", "figure"), Output("f5", "figure"), Output("f6", "figure"), Output("top", "data"),
        Input("model", "value"), Input("thr", "value"), Input("edu", "value"), Input("area", "value"),
        Input("emp", "value"), Input("cred", "value"), Input("loan", "value"), Input("inc", "value"))
    def update(model, thr, edu, area, emp, cred, loan, inc):
        d = df
        for col, v in (("Education", edu), ("Property_Area", area), ("Employment", emp), ("Credit", cred)):
            if v:
                d = d[d[col].isin(v)]
        d = d[d.LoanAmount.between(*loan)]
        d = d[(d.TotalIncome >= inc[0]) & ((d.TotalIncome <= inc[1]) | (inc[1] >= INC_MAX))]
        if d.empty:
            return [kpi("0", "No applicants match the filters")], *[go.Figure() for _ in range(6)], []

        d = d.assign(Risk=d[f"risk_{model}"])
        flagged = int((d.Risk >= thr).sum())
        kpis = [kpi(f"{len(d):,}", "Applicants in view"),
                kpi(f"{(d.Outcome == 'Approved').mean():.1%}", "Actual approval rate"),
                kpi(f"{d.Risk.mean():.1%}", "Avg predicted risk"),
                kpi(f"{flagged} ({flagged / len(d):.1%})", "Flagged high-risk"),
                kpi(f"{d.LoanAmount.mean():,.0f}k", "Avg loan amount"),
                kpi(f"{d.TotalIncome.mean():,.0f}", "Avg monthly income")]

        f1 = px.bar(approval(d, "Credit"), x="Credit", y="Approval %", text_auto=".1f",
                    color_discrete_sequence=["#2563eb"])
        f2 = px.bar(approval(d, "Property_Area"), x="Property_Area", y="Approval %", text_auto=".1f",
                    color_discrete_sequence=["#0d9488"])
        f3 = px.bar(approval(d, ["Education", "Employment"]), x="Education", y="Approval %",
                    color="Employment", barmode="group", text_auto=".1f")
        for f in (f1, f2, f3):
            f.update_yaxes(range=[0, 100])
        f4 = px.scatter(d, x="TotalIncome", y="LoanAmount", color="Outcome", color_discrete_map=COL,
                        opacity=.7, log_x=True, hover_data=["Loan_ID", "Credit", "Property_Area"])
        f4.update_xaxes(title="Total monthly income (log scale)")
        f4.update_yaxes(title="Loan amount (thousands)")
        f5 = px.histogram(d, x="Risk", color="Outcome", nbins=20, color_discrete_map=COL, barmode="stack")
        f5.add_vline(x=thr, line_dash="dash", line_color="#1d2433")
        f5.update_xaxes(title="Predicted risk of rejection", range=[0, 1])
        imp = IMP[model].head(10).iloc[::-1]
        f6 = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color="#2563eb"))
        f6.update_xaxes(title="Importance (%)")

        top = d.nlargest(10, "Risk").copy()
        top["RiskPct"] = (top.Risk * 100).round(1).astype(str) + "%"
        top["TotalIncome"] = top.TotalIncome.round(0).astype(int)
        top["LoanAmount"] = top.LoanAmount.round(0).astype(int)
        rows = top[["Loan_ID", "Education", "Employment", "Property_Area", "TotalIncome",
                    "LoanAmount", "Credit", "RiskPct", "Outcome"]].to_dict("records")
        return (kpis, style(f1, "Approval rate by credit history"), style(f2, "Approval rate by property area"),
                style(f3, "Approval rate by education & employment"), style(f4, "Income vs loan amount", 420),
                style(f5, "Predicted risk distribution"), style(f6, f"Feature importance - {model}"), rows)

    @app.callback(Output("roc", "figure"), Output("cm", "figure"), Output("comp", "data"),
                  Output("comp", "columns"), Input("model", "value"), Input("thr", "value"))
    def models_panel(model, thr):
        roc = go.Figure(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", showlegend=False,
                                   line=dict(dash="dash", color="#9aa3b5")))
        for n in MODELS:
            roc.add_scatter(x=ROC[n][0], y=ROC[n][1], mode="lines", name=f"{n} (AUC {AUC[n]:.2f})",
                            line=dict(width=4 if n == model else 2))
        roc.update_xaxes(title="False positive rate")
        roc.update_yaxes(title="True positive rate")
        roc.update_layout(legend=dict(orientation="h", y=-.25))

        pred = (TEST_P[model] >= thr).astype(int)
        cm = confusion_matrix(YTE, pred, labels=[0, 1])
        cmf = go.Figure(go.Heatmap(z=cm, x=["Not flagged", "Flagged high-risk"], y=["Approved", "Rejected"],
                                   text=cm, texttemplate="%{text}", colorscale="Blues", showscale=False))
        cmf.update_yaxes(autorange="reversed", title="Actual")
        cmf.update_xaxes(title="Predicted")

        rows = []
        for n in MODELS:
            p = (TEST_P[n] >= thr).astype(int)
            rows.append({"Model": n, "Accuracy": f"{accuracy_score(YTE, p):.1%}",
                         "Precision": f"{precision_score(YTE, p, zero_division=0):.1%}",
                         "Recall": f"{recall_score(YTE, p, zero_division=0):.1%}",
                         "F1": f"{f1_score(YTE, p, zero_division=0):.2f}", "AUC": f"{AUC[n]:.3f}"})
        return (style(roc, "ROC curves (hold-out set)"), style(cmf, f"Confusion matrix - {model}"),
                rows, [{"name": c, "id": c} for c in rows[0]])
