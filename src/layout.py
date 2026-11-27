"""Step 3 - page layout (styling lives in assets/style.css)."""
from dash import dash_table, dcc, html

from .data import INC_MAX, LOAN_MAX, LOAN_MIN, df
from .models import MODELS, RULES

CELL = {"padding": "6px", "border": "0", "borderBottom": "1px solid #e3e7ef", "textAlign": "left"}


def field(label, comp):
    return html.Div([html.Div(label, className="lbl"), comp])


def drop(id_, col):
    return dcc.Dropdown(id=id_, options=sorted(df[col].unique()), multi=True, placeholder="All")


def graph(id_):
    return html.Div(dcc.Graph(id=id_, config={"displayModeBar": False}), className="card")


layout = html.Div([
    html.Div([html.H1("Loan Applicant Risk Dashboard"),
              html.P(f"{len(df):,} loan applications · 4 ML models compared · "
                     "predicted risk = probability of loan REJECTION")], className="header"),

    html.Div(className="page", children=[
        html.Div("Note: this dataset records loan APPROVAL status, not default. Risk scores show how likely an "
                 "application is to be rejected - not whether an approved borrower would later default.",
                 className="card note"),

        html.Div(className="card grid filters", children=[
            field("Model", dcc.Dropdown(id="model", options=MODELS, value="Random Forest", clearable=False)),
            field("High-risk threshold (flag if risk ≥)",
                  dcc.Slider(id="thr", min=.1, max=.9, step=.05, value=.5,
                             marks={.1: ".1", .3: ".3", .5: ".5", .7: ".7", .9: ".9"},
                             tooltip={"placement": "bottom"})),
            field("Education", drop("edu", "Education")),
            field("Property area", drop("area", "Property_Area")),
            field("Employment", drop("emp", "Employment")),
            field("Credit history", drop("cred", "Credit")),
            field("Loan amount (thousands)",
                  dcc.RangeSlider(id="loan", min=LOAN_MIN, max=LOAN_MAX, value=[LOAN_MIN, LOAN_MAX],
                                  tooltip={"placement": "bottom"})),
            field("Total monthly income",
                  dcc.RangeSlider(id="inc", min=0, max=INC_MAX, step=500, value=[0, INC_MAX],
                                  tooltip={"placement": "bottom"})),
        ]),

        html.H2("Overview", className="section"),
        html.Div(id="kpis", className="grid kpis"),

        html.H2("Applicant patterns", className="section"),
        html.Div([graph("f1"), graph("f2"), graph("f3")], className="grid"),
        html.Div([graph("f4")], className="grid wide"),

        html.H2("Predicted risk & model comparison", className="section"),
        html.Div([graph("f5"), graph("f6")], className="grid"),
        html.Div([graph("roc"), graph("cm"),
                  html.Div([html.H3("Model comparison (25% hold-out test set)", className="card-title"),
                            dash_table.DataTable(
                                id="comp", style_header={"fontWeight": "700"},
                                style_cell={**CELL, "textAlign": "right"},
                                style_cell_conditional=[{"if": {"column_id": "Model"}, "textAlign": "left"}]),
                            html.P("Positive class = rejected / high-risk. Metrics use the threshold above.",
                                   className="hint")], className="card")], className="grid"),

        html.H2("Explainability & highest-risk applicants", className="section"),
        html.Div([
            html.Div([html.H3("Decision tree rules (interpretable)", className="card-title"),
                      html.Pre(RULES, className="rules")], className="card"),
            html.Div([html.H3("Highest-risk applicants in view", className="card-title"),
                      dash_table.DataTable(
                          id="top", style_table={"overflowX": "auto"}, style_header={"fontWeight": "700"},
                          style_cell=CELL,
                          columns=[{"name": n, "id": i} for n, i in
                                   [("Loan ID", "Loan_ID"), ("Education", "Education"),
                                    ("Employment", "Employment"), ("Area", "Property_Area"),
                                    ("Income", "TotalIncome"), ("Loan (k)", "LoanAmount"),
                                    ("Credit", "Credit"), ("Predicted risk", "RiskPct"), ("Actual", "Outcome")]],
                          style_data_conditional=[{"if": {"column_id": "RiskPct"}, "color": "#b91c1c",
                                                   "fontWeight": "700"}])], className="card"),
        ], className="grid wide"),
    ]),
])
