import os
import pickle
import sqlite3
from functools import wraps

import pandas as pd
from flask import Flask, flash, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "change-this-secret-key")
app.config["DATABASE"] = os.path.join(app.root_path, "database.db")
MODEL_PATH = os.path.join(app.root_path, "model.pkl")

with open(MODEL_PATH, "rb") as model_file:
    model = pickle.load(model_file)

if hasattr(model, "classes_") and len(model.classes_) < 2:
    raise RuntimeError(
        "Loaded model has fewer than 2 classes. Retrain it by running train_model.py."
    )


def get_db_connection():
    conn = sqlite3.connect(app.config["DATABASE"])
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db_connection()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            password TEXT NOT NULL,
            role TEXT DEFAULT 'user'
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS recommendations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            nitrogen REAL,
            phosphorus REAL,
            potassium REAL,
            temperature REAL,
            humidity REAL,
            ph REAL,
            rainfall REAL,
            prediction TEXT,
            soil_type TEXT,
            user_id INTEGER
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS deleted_users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            original_user_id INTEGER,
            username TEXT NOT NULL,
            deleted_by TEXT,
            deleted_at TEXT DEFAULT CURRENT_TIMESTAMP,
            history_records_deleted INTEGER DEFAULT 0
        )
        """
    )
    recommendation_columns = {
        row["name"]
        for row in conn.execute("PRAGMA table_info(recommendations)").fetchall()
    }
    if "soil_type" not in recommendation_columns:
        conn.execute("ALTER TABLE recommendations ADD COLUMN soil_type TEXT")
    if "user_id" not in recommendation_columns:
        conn.execute("ALTER TABLE recommendations ADD COLUMN user_id INTEGER")

    admin_exists = conn.execute(
        "SELECT id FROM users WHERE role = 'admin' ORDER BY id DESC LIMIT 1"
    ).fetchone()
    if not admin_exists:
        default_admin_username = os.environ.get("ADMIN_USERNAME", "admin")
        default_admin_password = os.environ.get("ADMIN_PASSWORD", "admin123")
        conn.execute(
            "INSERT INTO users (username, password, role) VALUES (?, ?, ?)",
            (default_admin_username, generate_password_hash(default_admin_password), "admin"),
        )
    conn.commit()
    conn.close()


def login_required(view_func):
    @wraps(view_func)
    def wrapped_view(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login"))
        return view_func(*args, **kwargs)

    return wrapped_view


def admin_required(view_func):
    @wraps(view_func)
    def wrapped_view(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("admin_login"))
        if (session.get("role") or "user") != "admin":
            flash("Admin access is required.", "error")
            return redirect(url_for("home"))
        return view_func(*args, **kwargs)

    return wrapped_view


def authenticate_user(username, password, required_role=None):
    conn = get_db_connection()
    user = conn.execute(
        "SELECT id, username, password, role FROM users WHERE username = ? ORDER BY id DESC LIMIT 1",
        (username,),
    ).fetchone()

    if not user:
        conn.close()
        return None

    user_role = user["role"] or "user"
    if required_role and user_role != required_role:
        conn.close()
        return None

    stored_password = user["password"] or ""
    if stored_password.startswith("pbkdf2:") or stored_password.startswith("scrypt:"):
        is_valid = check_password_hash(stored_password, password)
    else:
        is_valid = stored_password == password
        if is_valid:
            conn.execute(
                "UPDATE users SET password = ? WHERE id = ?",
                (generate_password_hash(password), user["id"]),
            )
            conn.commit()

    conn.close()

    if not is_valid:
        return None

    return {
        "id": user["id"],
        "username": user["username"],
        "role": user_role,
    }


def estimate_soil_type(nitrogen, phosphorus, potassium):
    total_nutrients = nitrogen + phosphorus + potassium
    nutrient_spread = max(nitrogen, phosphorus, potassium) - min(nitrogen, phosphorus, potassium)
    balance_ratio = nutrient_spread / total_nutrients if total_nutrients else 0

    if total_nutrients < 70:
        return "Sandy"

    if phosphorus >= nitrogen + 20 and phosphorus >= potassium + 20:
        return "Silty" if total_nutrients >= 125 else "Silty Loam"
    if potassium >= nitrogen + 20 and potassium >= phosphorus + 20:
        return "Clay" if total_nutrients >= 130 else "Clay Loam"
    if nitrogen >= phosphorus + 20 and nitrogen >= potassium + 20:
        return "Peaty" if total_nutrients >= 110 else "Sandy Loam"

    if balance_ratio <= 0.18:
        if total_nutrients < 105:
            return "Sandy Loam"
        if total_nutrients < 175:
            return "Loamy"
        return "Clay Loam"

    if balance_ratio <= 0.30:
        if total_nutrients < 95:
            return "Sandy Loam"
        if total_nutrients < 145:
            return "Loamy"
        return "Silty Loam"

    if total_nutrients < 100:
        return "Sandy"
    if phosphorus == max(nitrogen, phosphorus, potassium):
        return "Silty"
    if potassium == max(nitrogen, phosphorus, potassium):
        return "Clay"
    return "Sandy Loam"


FERTILIZER_RECOMMENDATIONS = {
    "rice": "Apply a balanced NPK dose (such as 10-26-26) at sowing and split nitrogen top-dressing with urea during growth.",
    "maize": "Use NPK fertilizer with higher nitrogen (for example 20-10-10), then apply urea in split doses after establishment.",
    "chickpea": "Use phosphorus-rich fertilizer like DAP at sowing and add rhizobium biofertilizer for better nitrogen fixation.",
    "kidneybeans": "Apply SSP or DAP at sowing with moderate potash; avoid excessive nitrogen to support healthy pod set.",
    "pigeonpeas": "Use basal phosphorus and potash with biofertilizer inoculation; keep nitrogen low to medium.",
    "mothbeans": "Apply light basal NPK and add organic compost; avoid heavy nitrogen for better flowering.",
    "mungbean": "Use phosphorus-rich starter dose and rhizobium inoculation; top-dress lightly if plants appear nitrogen-deficient.",
    "blackgram": "Apply balanced basal NPK with emphasis on phosphorus and add farmyard manure for soil health.",
    "lentil": "Use phosphorus-rich basal fertilizer and biofertilizer inoculation; keep nitrogen inputs minimal.",
    "pomegranate": "Use well-decomposed compost with NPK fertilizer in split applications; increase potash during fruiting.",
    "banana": "Apply high-potash fertilizer (such as 12-12-18) with regular nitrogen splits and micronutrients like magnesium.",
    "mango": "Use NPK plus organic manure seasonally; apply potassium and phosphorus before flowering and fruit development.",
    "grapes": "Apply balanced NPK with added potash and micronutrients (zinc/boron) based on growth stage.",
    "watermelon": "Use balanced basal NPK and increase potash during flowering and fruit enlargement.",
    "muskmelon": "Apply basal NPK and top-dress nitrogen and potash in small, frequent doses during vine growth.",
    "apple": "Use orchard-grade NPK with compost; prioritize phosphorus and potassium before flowering/fruit set.",
    "orange": "Apply citrus fertilizer rich in nitrogen and potash with micronutrients (especially zinc and iron).",
    "papaya": "Use balanced NPK and monthly split nitrogen-potash applications with organic matter support.",
    "coconut": "Apply coconut special NPK mix with magnesium and boron, plus annual organic manure.",
    "cotton": "Use NPK with moderate nitrogen and higher potash during boll formation; add sulfur if needed.",
    "jute": "Apply nitrogen-rich fertilizer early with balanced phosphorus and potassium for fiber strength.",
    "coffee": "Use NPK in split doses with organic compost and micronutrients, especially during flowering and berry development.",
}


def recommend_fertilizer(crop_name):
    normalized_name = "".join(ch for ch in crop_name.lower().strip() if ch.isalnum())
    recommendation = FERTILIZER_RECOMMENDATIONS.get(normalized_name)
    if recommendation:
        return recommendation
    return (
        "Use a soil-test-based balanced NPK fertilizer (for example 19-19-19) with compost "
        "or farmyard manure, and adjust nutrients by local agronomy guidance."
    )


@app.route("/register", methods=["GET", "POST"])
def register():
    if "user_id" in session:
        if (session.get("role") or "user") == "admin":
            return redirect(url_for("admin_history"))
        return redirect(url_for("home"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not username or not password:
            flash("Username and password are required.", "error")
            return render_template("register.html")

        if password != confirm_password:
            flash("Passwords do not match.", "error")
            return render_template("register.html")

        conn = get_db_connection()
        existing_user = conn.execute(
            "SELECT id FROM users WHERE username = ? ORDER BY id DESC LIMIT 1",
            (username,),
        ).fetchone()

        if existing_user:
            conn.close()
            flash("Username already exists. Please choose another one.", "error")
            return render_template("register.html")

        conn.execute(
            "INSERT INTO users (username, password, role) VALUES (?, ?, ?)",
            (username, generate_password_hash(password), "user"),
        )
        conn.commit()
        conn.close()

        flash("Registration successful. Please log in.", "success")
        return redirect(url_for("login"))

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if "user_id" in session:
        if (session.get("role") or "user") == "admin":
            return redirect(url_for("admin_history"))
        return redirect(url_for("home"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        if not username or not password:
            flash("Username and password are required.", "error")
            return render_template("login.html")

        user = authenticate_user(username, password)
        if not user:
            flash("Invalid username or password.", "error")
            return render_template("login.html")

        session.clear()
        session["user_id"] = user["id"]
        session["username"] = user["username"]
        session["role"] = user["role"]

        if user["role"] == "admin":
            flash("Admin login successful.", "success")
            return redirect(url_for("admin_history"))

        flash("Login successful.", "success")
        return redirect(url_for("home"))

    return render_template("login.html")


@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    if "user_id" in session:
        if (session.get("role") or "user") == "admin":
            return redirect(url_for("admin_history"))
        return redirect(url_for("home"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        if not username or not password:
            flash("Username and password are required.", "error")
            return render_template("admin_login.html")

        user = authenticate_user(username, password, required_role="admin")
        if not user:
            flash("Invalid admin username or password.", "error")
            return render_template("admin_login.html")

        session.clear()
        session["user_id"] = user["id"]
        session["username"] = user["username"]
        session["role"] = user["role"]
        flash("Admin login successful.", "success")
        return redirect(url_for("admin_history"))

    return render_template("admin_login.html")


@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "success")
    return redirect(url_for("login"))


@app.route("/")
@login_required
def home():
    if (session.get("role") or "user") == "admin":
        return redirect(url_for("admin_history"))
    active_tab = request.args.get("tab", "crop").strip().lower()
    if active_tab not in {"crop", "fertilizer"}:
        active_tab = "crop"
    return render_template(
        "index.html",
        form={},
        fertilizer_form={},
        active_tab=active_tab,
    )


@app.route("/admin/history")
@admin_required
def admin_history():
    selected_user_id = request.args.get("user_id", "").strip()
    conn = get_db_connection()

    users = conn.execute(
        """
        SELECT id, username
        FROM users
        WHERE role != 'admin'
        ORDER BY username COLLATE NOCASE ASC
        """
    ).fetchall()

    selected_user = None
    recommendations = []

    if users:
        user_lookup = {str(user["id"]): user for user in users}
        if selected_user_id in user_lookup:
            selected_user = user_lookup[selected_user_id]
        else:
            selected_user = users[0]
            selected_user_id = str(selected_user["id"])

        recommendations = conn.execute(
            """
            SELECT id, nitrogen, phosphorus, potassium, temperature, humidity, ph, rainfall, prediction, soil_type
            FROM recommendations
            WHERE user_id = ?
            ORDER BY id DESC
            """,
            (selected_user["id"],),
        ).fetchall()

    conn.close()
    return render_template(
        "admin_history.html",
        users=users,
        selected_user=selected_user,
        selected_user_id=selected_user_id,
        recommendations=recommendations,
    )


@app.route("/admin/deleted-users")
@admin_required
def deleted_users():
    conn = get_db_connection()
    rows = conn.execute(
        """
        SELECT id, original_user_id, username, deleted_by, deleted_at, history_records_deleted
        FROM deleted_users
        ORDER BY id DESC
        """
    ).fetchall()
    conn.close()
    return render_template("deleted_users.html", deleted_users=rows)


@app.route("/admin/change-credentials", methods=["GET", "POST"])
@admin_required
def change_admin_credentials():
    conn = get_db_connection()
    admin_user = conn.execute(
        "SELECT id, username, password, role FROM users WHERE id = ?",
        (session["user_id"],),
    ).fetchone()

    if not admin_user or (admin_user["role"] or "user") != "admin":
        conn.close()
        session.clear()
        flash("Admin session is invalid. Please log in again.", "error")
        return redirect(url_for("admin_login"))

    current_username = admin_user["username"]
    form_values = {"new_username": current_username}

    if request.method == "POST":
        current_password = request.form.get("current_password", "")
        new_username = request.form.get("new_username", "").strip()
        new_password = request.form.get("new_password", "")
        confirm_password = request.form.get("confirm_password", "")

        form_values = {"new_username": new_username or current_username}

        if not current_password:
            conn.close()
            flash("Current password is required.", "error")
            return render_template(
                "admin_credentials.html",
                current_username=current_username,
                form=form_values,
            )

        stored_password = admin_user["password"] or ""
        if stored_password.startswith("pbkdf2:") or stored_password.startswith("scrypt:"):
            is_valid_password = check_password_hash(stored_password, current_password)
        else:
            is_valid_password = stored_password == current_password
            if is_valid_password:
                conn.execute(
                    "UPDATE users SET password = ? WHERE id = ?",
                    (generate_password_hash(current_password), admin_user["id"]),
                )
                conn.commit()

        if not is_valid_password:
            conn.close()
            flash("Current password is incorrect.", "error")
            return render_template(
                "admin_credentials.html",
                current_username=current_username,
                form=form_values,
            )

        target_username = new_username or current_username
        if target_username != current_username:
            username_owner = conn.execute(
                "SELECT id FROM users WHERE username = ? AND id != ? ORDER BY id DESC LIMIT 1",
                (target_username, admin_user["id"]),
            ).fetchone()
            if username_owner:
                conn.close()
                flash("Username already exists. Please choose another one.", "error")
                return render_template(
                    "admin_credentials.html",
                    current_username=current_username,
                    form=form_values,
                )

        if new_password:
            if len(new_password) < 6:
                conn.close()
                flash("New password must be at least 6 characters long.", "error")
                return render_template(
                    "admin_credentials.html",
                    current_username=current_username,
                    form=form_values,
                )
            if new_password != confirm_password:
                conn.close()
                flash("New password and confirmation do not match.", "error")
                return render_template(
                    "admin_credentials.html",
                    current_username=current_username,
                    form=form_values,
                )

        updates = []
        update_params = []

        if target_username != current_username:
            updates.append("username = ?")
            update_params.append(target_username)

        if new_password:
            updates.append("password = ?")
            update_params.append(generate_password_hash(new_password))

        if not updates:
            conn.close()
            flash("No changes were provided.", "error")
            return render_template(
                "admin_credentials.html",
                current_username=current_username,
                form=form_values,
            )

        update_params.append(admin_user["id"])
        conn.execute(
            f"UPDATE users SET {', '.join(updates)} WHERE id = ?",
            update_params,
        )
        conn.commit()
        conn.close()

        session["username"] = target_username
        flash("Admin credentials updated successfully.", "success")
        return redirect(url_for("change_admin_credentials"))

    conn.close()
    return render_template(
        "admin_credentials.html",
        current_username=current_username,
        form=form_values,
    )


@app.route("/admin/history/delete", methods=["POST"])
@admin_required
def delete_user_record():
    selected_user_id = request.form.get("user_id", "").strip()
    record_id = request.form.get("record_id", "").strip()

    if not selected_user_id.isdigit() or not record_id.isdigit():
        flash("Please select a valid user and record.", "error")
        return redirect(url_for("admin_history", user_id=selected_user_id))

    conn = get_db_connection()
    selected_user = conn.execute(
        """
        SELECT id, username
        FROM users
        WHERE id = ? AND role != 'admin'
        """,
        (int(selected_user_id),),
    ).fetchone()

    if not selected_user:
        conn.close()
        flash("Selected user not found.", "error")
        return redirect(url_for("admin_history"))

    target_record = conn.execute(
        """
        SELECT id
        FROM recommendations
        WHERE id = ? AND user_id = ?
        """,
        (int(record_id), selected_user["id"]),
    ).fetchone()

    if not target_record:
        conn.close()
        flash("Selected record was not found for that user.", "error")
        return redirect(url_for("admin_history", user_id=selected_user["id"]))

    conn.execute(
        "DELETE FROM recommendations WHERE id = ? AND user_id = ?",
        (int(record_id), selected_user["id"]),
    )
    conn.commit()
    conn.close()

    flash(
        f"Deleted record ID {record_id} for {selected_user['username']}.",
        "success",
    )
    return redirect(url_for("admin_history", user_id=selected_user["id"]))


@app.route("/admin/user/delete", methods=["POST"])
@admin_required
def delete_user_account():
    selected_user_id = request.form.get("user_id", "").strip()
    if not selected_user_id.isdigit():
        flash("Please select a valid user.", "error")
        return redirect(url_for("admin_history"))

    conn = get_db_connection()
    selected_user = conn.execute(
        """
        SELECT id, username, role
        FROM users
        WHERE id = ?
        """,
        (int(selected_user_id),),
    ).fetchone()

    if not selected_user:
        conn.close()
        flash("Selected user not found.", "error")
        return redirect(url_for("admin_history"))

    if (selected_user["role"] or "user") == "admin":
        conn.close()
        flash("Admin accounts cannot be deleted from this panel.", "error")
        return redirect(url_for("admin_history"))

    deleted_history = conn.execute(
        "DELETE FROM recommendations WHERE user_id = ?",
        (selected_user["id"],),
    ).rowcount
    conn.execute(
        """
        INSERT INTO deleted_users (
            original_user_id, username, deleted_by, history_records_deleted
        ) VALUES (?, ?, ?, ?)
        """,
        (
            selected_user["id"],
            selected_user["username"],
            session.get("username", "admin"),
            deleted_history,
        ),
    )
    conn.execute(
        "DELETE FROM users WHERE id = ?",
        (selected_user["id"],),
    )
    conn.commit()
    conn.close()

    flash(
        f"Deleted user {selected_user['username']} and {deleted_history} history record(s).",
        "success",
    )
    return redirect(url_for("admin_history"))


@app.route("/predict", methods=["POST"])
@login_required
def predict():
    if (session.get("role") or "user") == "admin":
        flash("Admin accounts cannot submit crop predictions.", "error")
        return redirect(url_for("admin_history"))

    field_names = ["nitrogen", "phosphorus", "potassium", "temperature", "humidity", "ph", "rainfall"]
    model_columns = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

    form_values = {field: request.form.get(field, "").strip() for field in field_names}

    try:
        features = [float(form_values[field]) for field in field_names]
    except ValueError:
        flash("Please enter valid numeric values for all fields.", "error")
        return render_template(
            "index.html",
            form=form_values,
            fertilizer_form={},
            active_tab="crop",
        )

    input_frame = pd.DataFrame([dict(zip(model_columns, features))])
    prediction = model.predict(input_frame)[0]
    soil_type = estimate_soil_type(features[0], features[1], features[2])

    conn = get_db_connection()
    conn.execute(
        """
        INSERT INTO recommendations (
            nitrogen, phosphorus, potassium, temperature, humidity, ph, rainfall, prediction, soil_type, user_id
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (*features, str(prediction), soil_type, session["user_id"]),
    )
    conn.commit()
    conn.close()

    flash("Crop and soil type predictions generated successfully.", "success")
    return render_template(
        "index.html",
        result=prediction,
        soil_type=soil_type,
        form=form_values,
        fertilizer_form={},
        active_tab="crop",
    )


@app.route("/fertilizer-recommend", methods=["POST"])
@login_required
def fertilizer_recommend():
    if (session.get("role") or "user") == "admin":
        flash("Admin accounts cannot request fertilizer recommendations here.", "error")
        return redirect(url_for("admin_history"))

    crop_name = request.form.get("crop_name", "").strip()
    fertilizer_form = {"crop_name": crop_name}

    if not crop_name:
        flash("Please enter a crop name.", "error")
        return render_template(
            "index.html",
            form={},
            fertilizer_form=fertilizer_form,
            active_tab="fertilizer",
        )

    fertilizer_result = recommend_fertilizer(crop_name)
    flash("Fertilizer recommendation generated successfully.", "success")
    return render_template(
        "index.html",
        form={},
        fertilizer_form=fertilizer_form,
        active_tab="fertilizer",
        fertilizer_crop=crop_name,
        fertilizer_result=fertilizer_result,
    )


init_db()

if __name__ == "__main__":
    app.run(debug=True)
