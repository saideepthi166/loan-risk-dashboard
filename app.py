"""Entry point:  python app.py  ->  http://127.0.0.1:8050"""
from dash import Dash

from src.callbacks import register
from src.layout import layout

app = Dash(__name__, title="Loan Applicant Risk Dashboard")
app.layout = layout
register(app)
server = app.server  # for deployment (gunicorn app:server)

if __name__ == "__main__":
    app.run(debug=True)
