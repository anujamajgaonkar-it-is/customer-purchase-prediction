from flask import Flask, render_template, request
import joblib
import sqlite3

app = Flask(__name__)

# -------------------------------
# Load trained ML model
# -------------------------------
model = joblib.load("customer_buy_model.pkl")


# -------------------------------
# Database helper functions
# -------------------------------
def get_db_connection():
    conn = sqlite3.connect("database.db")
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = sqlite3.connect("database.db")
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            age INTEGER,
            income INTEGER,
            visits INTEGER,
            prediction TEXT
        )
    """)
    conn.commit()
    conn.close()


# Initialize DB
init_db()

# -------------------------------
# Routes
# -------------------------------


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    age = int(request.form["age"])
    income = int(request.form["income"])
    visits = int(request.form["visits"])

    # ML prediction
    result = model.predict([[age, income, visits]])
    prediction = "Will Buy" if result[0] == 1 else "Will Not Buy"

    # Save to database
    conn = get_db_connection()
    conn.execute(
        "INSERT INTO predictions (age, income, visits, prediction) VALUES (?, ?, ?, ?)",
        (age, income, visits, prediction),
    )
    conn.commit()
    conn.close()

    return render_template(
        "result.html", prediction=prediction, age=age, income=income, visits=visits
    )


@app.route("/history")
def history():
    conn = get_db_connection()
    records = conn.execute("SELECT * FROM predictions ORDER BY id DESC").fetchall()
    conn.close()
    return render_template("history.html", records=records)


# -------------------------------
# Run app
# -------------------------------
if __name__ == "__main__":
    app.run(debug=True)
