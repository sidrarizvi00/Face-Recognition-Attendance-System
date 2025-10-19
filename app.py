import os
import io
import threading
import sqlite3
import datetime
import json
from flask import Flask, render_template, request, jsonify, send_file, abort, session
from model import train_model_background, extract_embedding_for_image, MODEL_PATH, analyze_liveness_from_images

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(APP_DIR, "attendance.db")
DATASET_DIR = os.path.join(APP_DIR, "dataset")
os.makedirs(DATASET_DIR, exist_ok=True)

TRAIN_STATUS_FILE = os.path.join(APP_DIR, "train_status.json")

app = Flask(__name__, static_folder="static", template_folder="templates")
app.secret_key = os.environ.get("FLASK_SECRET", "dev-secret-change-me")

# Admin credentials for sensitive actions (set via environment variables in production)
ADMIN_USER = os.environ.get("ADMIN_USER", "admin")
ADMIN_PASS = os.environ.get("ADMIN_PASS", "admin123")

# Optional email (SMTP) settings for alerts
SMTP_HOST = os.environ.get("SMTP_HOST")
SMTP_PORT = int(os.environ.get("SMTP_PORT", "587"))
SMTP_USER = os.environ.get("SMTP_USER")
SMTP_PASS = os.environ.get("SMTP_PASS")
FROM_EMAIL = os.environ.get("FROM_EMAIL", SMTP_USER or "noreply@example.com")
SMTP_USE_TLS = os.environ.get("SMTP_USE_TLS", "true").lower() != "false"

def send_email(to_email, subject, body):
    """Send an email via configured SMTP. If not configured, log and return skipped."""
    if not (SMTP_HOST and SMTP_USER and SMTP_PASS and FROM_EMAIL):
        app.logger.info("[EMAIL SKIPPED - NOT CONFIGURED] to=%s subject=%s\n%s", to_email, subject, body)
        return False, "email not configured"
    try:
        import smtplib
        from email.message import EmailMessage
        msg = EmailMessage()
        msg["From"] = FROM_EMAIL
        msg["To"] = to_email
        msg["Subject"] = subject
        msg.set_content(body)
        with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=20) as server:
            if SMTP_USE_TLS:
                server.starttls()
            server.login(SMTP_USER, SMTP_PASS)
            server.send_message(msg)
        return True, "sent"
    except Exception as e:
        app.logger.error("email send error: %s", e)
        return False, str(e)

# ---------- DB helpers ----------
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""CREATE TABLE IF NOT EXISTS students (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    roll TEXT,
                    class TEXT,
                    section TEXT,
                    reg_no TEXT,
                    created_at TEXT,
                    guardian_email TEXT
                )""")
    c.execute("""CREATE TABLE IF NOT EXISTS attendance (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id INTEGER,
                    name TEXT,
                    timestamp TEXT,
                    subject TEXT
                )""")
    # Ensure 'subject' column exists for older DBs
    try:
        c.execute("PRAGMA table_info(attendance)")
        cols = [row[1] for row in c.fetchall()]
        if 'subject' not in cols:
            c.execute("ALTER TABLE attendance ADD COLUMN subject TEXT")
    except Exception:
        pass
    # Ensure 'guardian_email' column exists for older DBs
    try:
        c.execute("PRAGMA table_info(students)")
        s_cols = [row[1] for row in c.fetchall()]
        if 'guardian_email' not in s_cols:
            c.execute("ALTER TABLE students ADD COLUMN guardian_email TEXT")
    except Exception:
        pass
    conn.commit()
    conn.close()

init_db()

# ---------- Train status helpers ----------
def write_train_status(status_dict):
    with open(TRAIN_STATUS_FILE, "w") as f:
        json.dump(status_dict, f)

def read_train_status():
    if not os.path.exists(TRAIN_STATUS_FILE):
        return {"running": False, "progress": 0, "message": "Not trained"}
    with open(TRAIN_STATUS_FILE, "r") as f:
        return json.load(f)

# ensure initial train status file exists
write_train_status({"running": False, "progress": 0, "message": "No training yet."})

# ---------- Routes ----------
@app.route("/")
def index():
    return render_template("index.html")

# Dashboard simple API for attendance stats (last 30 days)
@app.route("/attendance_stats")
def attendance_stats():
    import pandas as pd
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT timestamp FROM attendance", conn)
    conn.close()
    if df.empty:
        from datetime import date, timedelta
        days = [(date.today() - datetime.timedelta(days=i)).strftime("%d-%b") for i in range(29, -1, -1)]
        return jsonify({"dates": days, "counts": [0]*30})
    df['date'] = pd.to_datetime(df['timestamp']).dt.date
    last_30 = [ (datetime.date.today() - datetime.timedelta(days=i)) for i in range(29, -1, -1) ]
    counts = [ int(df[df['date'] == d].shape[0]) for d in last_30 ]
    dates = [ d.strftime("%d-%b") for d in last_30 ]
    return jsonify({"dates": dates, "counts": counts})

# -------- Add student (form) --------
@app.route("/add_student", methods=["GET", "POST"])
def add_student():
    if request.method == "GET":
        return render_template("add_student.html")
    # POST: save student metadata and return student_id
    data = request.form
    name = data.get("name","").strip()
    roll = data.get("roll","").strip()
    cls = data.get("class","").strip()
    sec = data.get("sec","").strip()
    reg_no = data.get("reg_no","").strip()
    guardian_email = data.get("guardian_email", "").strip()
    if not name:
        return jsonify({"error":"name required"}), 400
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    now = datetime.datetime.utcnow().isoformat()
    c.execute("INSERT INTO students (name, roll, class, section, reg_no, created_at, guardian_email) VALUES (?, ?, ?, ?, ?, ?, ?)",
              (name, roll, cls, sec, reg_no, now, guardian_email))
    sid = c.lastrowid
    conn.commit()
    conn.close()
    # create dataset folder for this student
    os.makedirs(os.path.join(DATASET_DIR, str(sid)), exist_ok=True)
    return jsonify({"student_id": sid})

# -------- Upload face images (after capture) --------
@app.route("/upload_face", methods=["POST"])
def upload_face():
    student_id = request.form.get("student_id")
    if not student_id:
        return jsonify({"error":"student_id required"}), 400
    files = request.files.getlist("images[]")
    saved = 0
    folder = os.path.join(DATASET_DIR, student_id)
    if not os.path.isdir(folder):
        os.makedirs(folder, exist_ok=True)
    for f in files:
        try:
            fname = f"{datetime.datetime.utcnow().timestamp():.6f}_{saved}.jpg"
            path = os.path.join(folder, fname)
            f.save(path)
            saved += 1
        except Exception as e:
            app.logger.error("save error: %s", e)
    return jsonify({"saved": saved})

# -------- Train model (start background thread) --------
@app.route("/train_model", methods=["GET"])
def train_model_route():
    # if already running, respond accordingly
    status = read_train_status()
    if status.get("running"):
        return jsonify({"status":"already_running"}), 202
    # reset status
    write_train_status({"running": True, "progress": 0, "message": "Starting training"})
    # start background thread
    t = threading.Thread(target=train_model_background, args=(DATASET_DIR, lambda p,m: write_train_status({"running": True, "progress": p, "message": m})))
    t.daemon = True
    t.start()
    return jsonify({"status":"started"}), 202

# -------- Train progress (polling) --------
@app.route("/train_status", methods=["GET"])
def train_status():
    return jsonify(read_train_status())

# -------- Mark attendance page --------
@app.route("/mark_attendance", methods=["GET"])
def mark_attendance_page():
    return render_template("mark_attendance.html")

# -------- Recognize face endpoint (POST image) --------
@app.route("/recognize_face", methods=["POST"])
def recognize_face():
    # server-side liveness gate: require a recent liveness pass in this session
    try:
        lp = session.get("liveness_passed_at")
        if not lp:
            return jsonify({"recognized": False, "error": "liveness not verified"}), 400
        t = datetime.datetime.fromisoformat(lp)
        if (datetime.datetime.utcnow() - t).total_seconds() > 15:
            return jsonify({"recognized": False, "error": "liveness expired"}), 400
    except Exception:
        return jsonify({"recognized": False, "error": "liveness not verified"}), 400
    if "image" not in request.files:
        return jsonify({"recognized": False, "error":"no image"}), 400
    img_file = request.files["image"]
    subject = request.form.get("subject", "").strip()
    if not subject:
        return jsonify({"recognized": False, "error":"subject required"}), 400
    # optional burst frames for server-side liveness analysis
    burst_files = request.files.getlist("frames[]") or []
    if not burst_files or len(burst_files) < 4:
        return jsonify({"recognized": False, "error":"liveness frames required"}), 400
    try:
        frames_bytes = [bf.read() for bf in burst_files if bf]
        passed, info = analyze_liveness_from_images(frames_bytes)
        if not passed:
            return jsonify({"recognized": False, "error":"liveness failed", "details": info}), 400
    except Exception as e:
        app.logger.error("burst liveness error: %s", e)
        return jsonify({"recognized": False, "error":"liveness processing error"}), 500
    try:
        emb = extract_embedding_for_image(img_file.stream)
        if emb is None:
            return jsonify({"recognized": False, "error":"no face detected"}), 200
        # attempt prediction
        from model import load_model_if_exists, predict_with_model
        clf = load_model_if_exists()
        if clf is None:
            return jsonify({"recognized": False, "error":"model not trained"}), 200
        pred_label, conf = predict_with_model(clf, emb)
        # threshold confidence
        if conf < 0.5:
            return jsonify({"recognized": False, "confidence": float(conf)}), 200
        # find student name
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("SELECT name FROM students WHERE id=?", (int(pred_label),))
        row = c.fetchone()
        name = row[0] if row else "Unknown"

        # de-duplicate: only one attendance per student per day per subject
        today = datetime.date.today().isoformat()
        c.execute("SELECT 1 FROM attendance WHERE student_id=? AND date(timestamp)=? AND subject=? LIMIT 1", (int(pred_label), today, subject))
        already_marked = c.fetchone() is not None
        if not already_marked:
            # save attendance record with timestamp
            ts = datetime.datetime.utcnow().isoformat()
            c.execute("INSERT INTO attendance (student_id, name, timestamp, subject) VALUES (?, ?, ?, ?)", (int(pred_label), name, ts, subject))
            conn.commit()
        conn.close()
        return jsonify({
            "recognized": True,
            "student_id": int(pred_label),
            "name": name,
            "confidence": float(conf),
            "already_marked": already_marked,
            "subject": subject
        }), 200
    except Exception as e:
        app.logger.exception("recognize error")
        return jsonify({"recognized": False, "error": str(e)}), 500

# -------- Liveness passed (client signals after challenge) --------
@app.route("/liveness_passed", methods=["POST"])
def liveness_passed():
    # mark in session with short TTL (checked by /recognize_face)
    session["liveness_passed_at"] = datetime.datetime.utcnow().isoformat()
    return jsonify({"ok": True})

# -------- Attendance records & filters --------
@app.route("/attendance_record", methods=["GET"])
def attendance_record():
    period = request.args.get("period", "all")  # all, daily, weekly, monthly
    subject = request.args.get("subject", "").strip()
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    q = "SELECT id, student_id, name, timestamp, subject FROM attendance"
    where_clauses = []
    params = []
    if period == "daily":
        today = datetime.date.today().isoformat()
        where_clauses.append("date(timestamp) = ?")
        params.append(today)
    elif period == "weekly":
        start = (datetime.date.today() - datetime.timedelta(days=7)).isoformat()
        where_clauses.append("date(timestamp) >= ?")
        params.append(start)
    elif period == "monthly":
        start = (datetime.date.today() - datetime.timedelta(days=30)).isoformat()
        where_clauses.append("date(timestamp) >= ?")
        params.append(start)
    if subject:
        where_clauses.append("subject = ?")
        params.append(subject)
    if where_clauses:
        q += " WHERE " + " AND ".join(where_clauses)
    q += " ORDER BY timestamp DESC LIMIT 5000"
    c.execute(q, tuple(params))
    rows = c.fetchall()

    # distinct subjects for UI filter
    c.execute("SELECT DISTINCT subject FROM attendance WHERE subject IS NOT NULL AND subject <> '' ORDER BY subject ASC")
    subjects = [r[0] for r in c.fetchall()]
    conn.close()
    return render_template("attendance_record.html", records=rows, period=period, subject=subject, subjects=subjects)

# -------- Admin reset all data --------
@app.route("/reset_all", methods=["POST"])
def reset_all():
    # simple confirmation to prevent accidental reset
    confirm = request.form.get("confirm", "")
    if confirm != "RESET":
        return jsonify({"error": "confirmation required: set confirm=RESET"}), 400

    # auth check
    username = request.form.get("username", "")
    password = request.form.get("password", "")
    if not (username == ADMIN_USER and password == ADMIN_PASS):
        return jsonify({"error": "unauthorized"}), 401

    # 1) Remove database file entirely and recreate empty schema
    try:
        if os.path.exists(DB_PATH):
            os.remove(DB_PATH)
    except Exception as e:
        app.logger.error("db file delete error: %s", e)
        # fallback: try to wipe tables if file couldn't be removed
        try:
            conn = sqlite3.connect(DB_PATH)
            c = conn.cursor()
            c.execute("DELETE FROM attendance")
            c.execute("DELETE FROM students")
            conn.commit()
            conn.close()
        except Exception as e2:
            app.logger.error("db wipe error: %s", e2)
    # Recreate schema
    try:
        init_db()
    except Exception as e:
        app.logger.error("db init error: %s", e)

    # 2) Delete dataset subfolders/files but keep the root folder
    try:
        import shutil
        if os.path.isdir(DATASET_DIR):
            for name in os.listdir(DATASET_DIR):
                path = os.path.join(DATASET_DIR, name)
                if os.path.isdir(path):
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    try:
                        os.remove(path)
                    except Exception:
                        pass
    except Exception as e:
        app.logger.error("dataset cleanup error: %s", e)

    # 3) Remove trained model if exists
    try:
        if os.path.exists(MODEL_PATH):
            os.remove(MODEL_PATH)
    except Exception as e:
        app.logger.error("model cleanup error: %s", e)

    # 4) Reset training status
    write_train_status({"running": False, "progress": 0, "message": "No training yet."})

    return jsonify({"reset": True})

# -------- CSV download --------
@app.route("/download_csv", methods=["GET"])
def download_csv():
    subject = request.args.get("subject", "").strip()
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    if subject:
        c.execute("SELECT id, student_id, name, timestamp, subject FROM attendance WHERE subject=? ORDER BY timestamp DESC", (subject,))
    else:
        c.execute("SELECT id, student_id, name, timestamp, subject FROM attendance ORDER BY timestamp DESC")
    rows = c.fetchall()
    conn.close()
    output = io.StringIO()
    output.write("id,student_id,name,timestamp,subject\n")
    for r in rows:
        output.write(f'{r[0]},{r[1]},{r[2]},{r[3]},{(r[4] or "")}\n')
    mem = io.BytesIO()
    mem.write(output.getvalue().encode("utf-8"))
    mem.seek(0)
    name = "attendance.csv" if not subject else f"attendance_{subject}.csv"
    return send_file(mem, as_attachment=True, download_name=name, mimetype="text/csv")

# -------- Subjects list (for UI suggestions) --------
@app.route("/subjects", methods=["GET"])
def subjects_list():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT DISTINCT subject FROM attendance WHERE subject IS NOT NULL AND subject <> '' ORDER BY subject ASC")
    rows = [r[0] for r in c.fetchall()]
    conn.close()
    return jsonify({"subjects": rows})

# -------- Overall attendance (subject-agnostic) --------
def compute_overall_attendance():
    """Return list of {id, name, overall_pct, per_subject, email} and subject totals (distinct days)."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT subject, COUNT(DISTINCT date(timestamp)) FROM attendance WHERE subject IS NOT NULL AND subject <> '' GROUP BY subject")
    subj_totals = {row[0]: int(row[1]) for row in c.fetchall()}
    c.execute("SELECT id, name, guardian_email FROM students")
    students = c.fetchall()
    results = []
    for sid, name, email in students:
        per_subject = {}
        for subj, total_days in subj_totals.items():
            if total_days <= 0:
                continue
            c.execute("SELECT COUNT(DISTINCT date(timestamp)) FROM attendance WHERE student_id=? AND subject=?", (sid, subj))
            attended_days = int(c.fetchone()[0])
            pct = (attended_days / total_days) * 100.0 if total_days else 0.0
            per_subject[subj] = round(pct, 2)
        overall = round(sum(per_subject.values()) / len(per_subject), 2) if per_subject else 0.0
        results.append({"id": sid, "name": name, "overall_pct": overall, "per_subject": per_subject, "email": email or ""})
    conn.close()
    return results, subj_totals

@app.route("/overall_attendance", methods=["GET"])
def overall_attendance_page():
    rows, subjects = compute_overall_attendance()
    subjects = list(subjects.keys())
    return render_template("overall_attendance.html", rows=rows, subjects=subjects)

@app.route("/send_alerts", methods=["POST"])
def send_alerts():
    try:
        threshold = float(request.form.get("threshold", "75"))
    except Exception:
        threshold = 75.0
    rows, _ = compute_overall_attendance()
    to_alert = [r for r in rows if r.get("overall_pct", 0.0) < threshold and r.get("email")] 
    sent = []
    skipped = []
    for r in to_alert:
        ok, msg = send_email(
            r["email"],
            "Attendance Alert",
            (
                f"Dear Guardian,\n\n"
                f"This is to inform you that {r['name']} (ID {r['id']}) has an overall attendance of {r['overall_pct']}%, "
                f"which is below the threshold of {threshold}%. Please ensure regular attendance.\n\n"
                f"Regards,\nAttendance System"
            )
        )
        if ok:
            sent.append({"id": r["id"], "name": r["name"], "email": r["email"]})
        else:
            skipped.append({"id": r["id"], "name": r["name"], "email": r["email"], "reason": msg})
    return jsonify({"threshold": threshold, "sent": sent, "skipped": skipped, "count": len(sent)})

# -------- Students API for listing/editing --------
@app.route("/students", methods=["GET"])
def students_list():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT id, name, roll, class, section, reg_no, created_at FROM students ORDER BY id DESC")
    rows = c.fetchall()
    conn.close()
    data = [ {"id":r[0],"name":r[1],"roll":r[2],"class":r[3],"section":r[4],"reg_no":r[5],"created_at":r[6]} for r in rows ]
    return jsonify({"students": data})

@app.route("/students/<int:sid>", methods=["DELETE"])
def delete_student(sid):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("DELETE FROM students WHERE id=?", (sid,))
    c.execute("DELETE FROM attendance WHERE student_id=?", (sid,))
    conn.commit()
    conn.close()
    # also delete dataset folder
    folder = os.path.join(DATASET_DIR, str(sid))
    if os.path.isdir(folder):
        import shutil
        shutil.rmtree(folder, ignore_errors=True)
    return jsonify({"deleted": True})

# ---------------- run ------------------------
if __name__ == "__main__":
    app.run(debug=True)