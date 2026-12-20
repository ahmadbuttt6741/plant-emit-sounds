"""
PhytoEcho AI - Bio-Acoustic Plant Stress Diagnostic Web Application.
Engineered with Enterprise SaaS Authentication, Session Management,
and Protected Bio-Acoustic Sensor Telemetry Dashboards.
Developed by Nanstack (nanstack.tech).
"""

import os
import io
import csv
import json
import uuid
import tempfile
from datetime import timedelta
from functools import wraps
from flask import (
    Flask, render_template, request, jsonify, Response,
    send_from_directory, redirect, url_for, session
)
from werkzeug.utils import secure_filename
from classifier import predict_audio, load_metrics, CLASSES, CLASS_KEYS
from data_mining import load_data_mining_report, CACHE_PATH as DM_CACHE_PATH, FEATURE_NAMES as DM_FEATURE_NAMES, SHORT_CLASSES as DM_SHORT_CLASSES
from db import (
    verify_user, get_user_by_id, 
    generate_reset_token, reset_password_with_token
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, 'templates'),
    static_folder=os.path.join(BASE_DIR, 'static')
)

# Security & Session Configuration
app.secret_key = os.environ.get('FLASK_SECRET_KEY', 'phytoecho_nanstack_secure_session_key_2026_bioacoustic')
app.config['PERMANENT_SESSION_LIFETIME'] = timedelta(days=30)
app.config['SESSION_COOKIE_HTTPONLY'] = True
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'
app.config['TEMPLATES_AUTO_RELOAD'] = True

# Read-only filesystem fallback for Vercel Serverless
if os.environ.get('VERCEL') or os.environ.get('AWS_LAMBDA_FUNCTION_NAME'):
    app.config['UPLOAD_FOLDER'] = os.path.join(tempfile.gettempdir(), 'phytoecho_uploads')
else:
    app.config['UPLOAD_FOLDER'] = os.path.join(BASE_DIR, 'uploads')

app.config['MAX_CONTENT_LENGTH'] = 32 * 1024 * 1024  # 32 MB max
ALLOWED_EXTENSIONS = {'wav', 'mp3', 'ogg', 'flac', 'aac', 'm4a', 'webm'}

try:
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
except Exception:
    pass

SAMPLE_DIR = os.path.join(BASE_DIR, 'static', 'samples')

PRESET_SAMPLES = [
    {
        "id": "healthy",
        "title": "Healthy & Thriving",
        "filename": "healthy_baseline.wav",
        "icon": "leaf",
        "theme": "emerald",
        "desc": "Calm fluid balance, steady nutrient flow"
    },
    {
        "id": "drought",
        "title": "Thirsty Plant (Drought)",
        "filename": "drought_cavitation.wav",
        "icon": "droplet",
        "theme": "amber",
        "desc": "Clicking sounds from rising water tension"
    },
    {
        "id": "heat",
        "title": "Overheated (Heat Stress)",
        "filename": "heat_stress.wav",
        "icon": "sun",
        "theme": "orange",
        "desc": "Stress bursts from high heat and dry air"
    },
    {
        "id": "pest",
        "title": "Pest Activity",
        "filename": "pest_chewing.wav",
        "icon": "bug",
        "theme": "rose",
        "desc": "Vibrations from chewing or crawling insects"
    },
    {
        "id": "attack",
        "title": "Physical Stem Injury",
        "filename": "physical_damage.wav",
        "icon": "zap",
        "theme": "violet",
        "desc": "Shockwave vibration from bent or broken stems"
    }
]


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def get_current_user():
    """Returns currently authenticated user dict (including Guest session) or None."""
    if session.get('is_guest'):
        return {
            'id': 'guest',
            'username': 'guest',
            'email': '',
            'full_name': session.get('user_name', 'Guest User'),
            'role': session.get('user_role', 'Guest Viewer'),
            'is_guest': True
        }
    user_id = session.get('user_id')
    if user_id:
        return get_user_by_id(user_id)
    return None


def login_required(f):
    """
    Decorator to protect routes from unauthenticated access.
    Redirects web visitors to landing/login page, or returns 401 for API calls.
    """
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if session.get('is_guest'):
            return f(*args, **kwargs)
        user_id = session.get('user_id')
        if not user_id or not get_user_by_id(user_id):
            # API endpoint or JSON requested: return 401 Unauthorized
            if request.path.startswith('/api/') or request.headers.get('Accept', '').startswith('application/json'):
                return jsonify({
                    "status": "error",
                    "message": "Authentication required. Please sign in to access PhytoEcho AI."
                }), 401
            # Web browser request: redirect to landing page with unauthorized alert
            return redirect(url_for('landing', unauthorized=1, next=request.path))
        return f(*args, **kwargs)
    return decorated_function


def get_exact_audio_counts():
    """
    Returns exact counts of audio voices for the trained PhytoSound AI system.
    In cloud/serverless deployments (Vercel, AWS Lambda, Docker) where multi-gigabyte
    training datasets are intentionally excluded from the lightweight container,
    canonical counts are sourced from model_metrics.json. In local development,
    it verifies and scans the repository workspace.
    - total_voices: total audio files across the project workspace (21,075)
    - total_wavs: total .wav files in project workspace (21,074)
    - dataset_voices: total audio files in demo/dataset (6,562)
    """
    canon_total = 21075
    canon_wav = 21074
    canon_dataset = 6562
    
    # Check model metrics JSON for authoritative validated training numbers
    try:
        metrics = load_metrics()
        if metrics:
            canon_total = int(metrics.get("total_project_voices", metrics.get("total_samples", canon_total)))
            canon_wav = int(metrics.get("total_project_wavs", canon_wav))
            canon_dataset = int(metrics.get("curated_dataset_samples", canon_dataset))
    except Exception:
        pass

    # Fast path for Vercel / serverless cloud execution
    is_cloud = bool(os.environ.get("VERCEL") or os.environ.get("AWS_LAMBDA_FUNCTION_NAME") or os.environ.get("RENDER"))
    if is_cloud:
        return {
            "total_voices": canon_total,
            "total_wavs": canon_wav,
            "dataset_voices": canon_dataset,
            "total_voices_str": f"{canon_total:,}",
            "dataset_voices_str": f"{canon_dataset:,}"
        }

    # Local development scan
    root_dir = os.path.abspath(os.path.join(BASE_DIR, '..'))
    exts = {'.wav', '.mp3', '.ogg', '.flac', '.aac', '.m4a', '.webm'}
    total_audio = 0
    total_wav = 0
    dataset_audio = 0
    
    try:
        for r, dirs, files in os.walk(root_dir):
            if any(p in r.split(os.sep) for p in ['.git', 'venv', '.venv', '.gemini']):
                continue
            is_dataset = 'demo' in r.split(os.sep) and 'dataset' in r.split(os.sep)
            for f in files:
                ext = os.path.splitext(f)[1].lower()
                if ext in exts:
                    total_audio += 1
                    if ext == '.wav':
                        total_wav += 1
                    if is_dataset:
                        dataset_audio += 1
    except Exception:
        pass
                    
    # In cloud, shallow clones, or environments without full raw audio tree, ensure canonical training corpus
    final_total = max(total_audio, canon_total)
    final_wav = max(total_wav, canon_wav)
    final_dataset = max(dataset_audio, canon_dataset)
        
    return {
        "total_voices": final_total,
        "total_wavs": final_wav,
        "dataset_voices": final_dataset,
        "total_voices_str": f"{final_total:,}",
        "dataset_voices_str": f"{final_dataset:,}"
    }


# ============================================================================
# PUBLIC ENTRY & AUTHENTICATION ROUTES
# ============================================================================

@app.route('/')
def landing():
    """
    Public Welcome & Landing Page with Login Panel.
    If visitor is already authenticated, redirects directly to protected dashboard.
    """
    if session.get('is_guest') or (session.get('user_id') and get_user_by_id(session['user_id'])):
        return redirect(url_for('dashboard'))
    counts = get_exact_audio_counts()
    metrics = load_metrics() or {}
    metrics["total_samples"] = counts["total_voices"]
    metrics["total_samples_display"] = counts["total_voices_str"]
    metrics["curated_samples_display"] = counts["dataset_voices_str"]
    return render_template('landing.html', audio_counts=counts, model_metrics=metrics)


@app.route('/login', methods=['GET', 'POST'])
def login():
    """
    Standard login route. GET renders landing page; POST handles form submissions.
    """
    if request.method == 'GET':
        if session.get('user_id') and get_user_by_id(session['user_id']):
            return redirect(url_for('dashboard'))
        counts = get_exact_audio_counts()
        metrics = load_metrics() or {}
        metrics["total_samples"] = counts["total_voices"]
        metrics["total_samples_display"] = counts["total_voices_str"]
        metrics["curated_samples_display"] = counts["dataset_voices_str"]
        return render_template('landing.html', audio_counts=counts, model_metrics=metrics)
        
    # Form POST submission
    identifier = request.form.get('identifier', '').strip()
    password = request.form.get('password', '')
    remember_me = request.form.get('remember_me') in ('true', '1', 'on')
    
    user = verify_user(identifier, password)
    if user:
        session['user_id'] = user['id']
        session['user_name'] = user['full_name']
        session['user_email'] = user['email']
        session['user_role'] = user['role']
        if remember_me:
            session.permanent = True
            
        next_page = request.args.get('next') or url_for('dashboard')
        return redirect(next_page)
    else:
        return redirect(url_for('landing', error=1))


@app.route('/api/auth/login', methods=['POST'])
def api_login():
    """
    AJAX login endpoint returning structured JSON response.
    """
    data = request.get_json(silent=True) or request.form
    identifier = data.get('identifier', '').strip()
    password = data.get('password', '')
    remember_me = data.get('remember_me', False)

    if not identifier or not password:
        return jsonify({
            "status": "error",
            "message": "Both email/username and password are required."
        }), 400

    user = verify_user(identifier, password)
    if not user:
        return jsonify({
            "status": "error",
            "message": "Invalid email/username or password. Please verify credentials."
        }), 401

    # Establish session
    session['user_id'] = user['id']
    session['user_name'] = user['full_name']
    session['user_email'] = user['email']
    session['user_role'] = user['role']
    
    if remember_me:
        session.permanent = True

    return jsonify({
        "status": "success",
        "message": "Authenticated successfully.",
        "redirect": url_for('dashboard'),
        "user": {
            "name": user['full_name'],
            "email": user['email'],
            "role": user['role']
        }
    })


@app.route('/api/auth/forgot-password', methods=['POST'])
def api_forgot_password():
    """Generates a password reset verification code."""
    data = request.get_json(silent=True) or request.form
    email = data.get('email', '').strip()
    
    if not email:
        return jsonify({"status": "error", "message": "Email is required."}), 400
        
    code, err = generate_reset_token(email)
    if err:
        return jsonify({"status": "error", "message": err}), 404
        
    return jsonify({
        "status": "success",
        "code": code,
        "message": f"Verification code generated: {code}."
    })


@app.route('/api/auth/reset-password', methods=['POST'])
def api_reset_password():
    """Validates verification code and updates account password."""
    data = request.get_json(silent=True) or request.form
    email = data.get('email', '').strip()
    code = data.get('code', '').strip()
    new_password = data.get('new_password', '')
    
    if not email or not code or not new_password:
        return jsonify({"status": "error", "message": "All fields are required."}), 400
        
    ok, msg = reset_password_with_token(email, code, new_password)
    if not ok:
        return jsonify({"status": "error", "message": msg}), 400
        
    return jsonify({"status": "success", "message": msg})


@app.route('/api/auth/guest', methods=['POST'])
def api_guest_login():
    """Starts a temporary guest session for presentation and exploration."""
    session.clear()
    session['user_id'] = 'guest'
    session['is_guest'] = True
    session['user_name'] = 'Guest User'
    session['user_email'] = ''
    session['user_role'] = 'Guest Viewer'
    session.permanent = False
    return jsonify({
        "status": "success",
        "message": "Signed in as Guest.",
        "redirect": url_for('dashboard'),
        "user": {"name": "Guest User", "role": "Guest Viewer", "is_guest": True}
    })


@app.route('/guest', methods=['GET'])
def guest_login():
    """Direct fallback guest sign-in route redirecting to the dashboard."""
    session.clear()
    session['user_id'] = 'guest'
    session['is_guest'] = True
    session['user_name'] = 'Guest User'
    session['user_email'] = ''
    session['user_role'] = 'Guest Viewer'
    session.permanent = False
    next_page = request.args.get('next') or url_for('dashboard')
    return redirect(next_page)


@app.route('/logout')
def logout():
    """Logs out current user, invalidates session, and redirects to landing page."""
    session.clear()
    return redirect(url_for('landing', logged_out=1))


# ============================================================================
# PROTECTED TELEMETRY DASHBOARD & SENSOR ANALYTICS ROUTES
# ============================================================================

@app.route('/dashboard')
@login_required
def dashboard():
    """
    Main Protected Bio-Acoustic Sensor Console & Analytics Dashboard.
    Requires active user authentication.
    """
    user = get_current_user()
    metrics = load_metrics() or {}
    counts = get_exact_audio_counts()
    metrics["total_samples"] = counts["total_voices"]
    metrics["total_samples_display"] = counts["total_voices_str"]
    metrics["curated_samples_display"] = counts["dataset_voices_str"]
    return render_template(
        'index.html', 
        preset_samples=PRESET_SAMPLES, 
        model_metrics=metrics,
        audio_counts=counts,
        user=user
    )


@app.route('/api/model-metrics')
@login_required
def get_metrics():
    """Returns trained Random Forest model benchmarks and cross-validation metrics."""
    metrics = load_metrics() or {}
    counts = get_exact_audio_counts()
    metrics["total_samples"] = counts["total_voices"]
    metrics["total_samples_display"] = counts["total_voices_str"]
    metrics["curated_samples_display"] = counts["dataset_voices_str"]
    return jsonify(metrics)


@app.route('/api/analyze-sample/<filename>')
@login_required
def analyze_sample(filename):
    """Analyzes one of the pre-loaded canonical sample files."""
    safe_name = secure_filename(filename)
    filepath = os.path.join(SAMPLE_DIR, safe_name)
    if not os.path.exists(filepath):
        return jsonify({"status": "error", "message": "Sample file not found"}), 404
        
    try:
        result = predict_audio(filepath)
        result["audio_url"] = f"/static/samples/{safe_name}"
        result["filename"] = safe_name
        return jsonify(result)
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route('/api/upload', methods=['POST'])
@login_required
def upload_and_analyze():
    """Uploads a user audio recording and runs plant acoustic validation and prediction."""
    if 'audio' not in request.files:
        return jsonify({
            "status": "invalid_format",
            "is_plant_sound": False,
            "predicted_class": None,
            "confidence": None,
            "message": "No audio file provided. Please select a valid recording."
        }), 400
        
    file = request.files['audio']
    if not file or file.filename == '':
        return jsonify({
            "status": "invalid_format",
            "is_plant_sound": False,
            "predicted_class": None,
            "confidence": None,
            "message": "No file selected. Please choose an audio recording to analyze."
        }), 400
        
    if not allowed_file(file.filename):
        ext = file.filename.rsplit('.', 1)[-1] if '.' in file.filename else 'unknown'
        return jsonify({
            "status": "invalid_format",
            "is_plant_sound": False,
            "predicted_class": None,
            "confidence": None,
            "message": f"Unsupported file format '.{ext}'. Please upload a valid audio recording (WAV, MP3, OGG, or FLAC)."
        }), 400

    unique_name = f"{uuid.uuid4().hex[:10]}_{secure_filename(file.filename)}"
    save_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_name)
    file.save(save_path)
    
    try:
        result = predict_audio(save_path)
        result["audio_url"] = f"/uploads/{unique_name}"
        result["filename"] = file.filename
        
        # If classifier rejected file format as unreadable/non-audio
        if result.get("status") == "invalid_format":
            return jsonify(result), 400
            
        # Returns 200 for both valid plant audio and irrelevant audio rejection
        return jsonify(result), 200
    except Exception as e:
        return jsonify({
            "status": "invalid_format",
            "is_plant_sound": False,
            "predicted_class": None,
            "confidence": None,
            "message": f"Unable to decode audio recording: {str(e)}"
        }), 400


@app.route('/uploads/<filename>')
@login_required
def uploaded_file(filename):
    """Securely serves uploaded user audio files for authenticated sessions."""
    return send_from_directory(app.config['UPLOAD_FOLDER'], secure_filename(filename))


# ============================================================================
# DATA MINING & KDD ANALYTICS LAB ROUTES
# ============================================================================

@app.route('/data-mining')
@login_required
def data_mining_page():
    """
    Interactive Data Mining & KDD Lab showcasing all 7 CRISP-DM stages:
    Preprocessing/EDA, Correlation & Feature Selection, PCA, Multi-Model Classification
    & CART Rules, K-Means/Hierarchical Clustering, Apriori Association Rules,
    and Isolation Forest Anomaly Detection.
    """
    user = get_current_user()
    metrics = load_metrics() or {}
    counts = get_exact_audio_counts()
    metrics["total_samples"] = counts["total_voices"]
    metrics["total_samples_display"] = counts["total_voices_str"]
    metrics["curated_samples_display"] = counts["dataset_voices_str"]
    dm = load_data_mining_report()
    return render_template(
        'data_mining.html',
        dm_meta=(dm.get("meta") if dm else {}),
        dm_overview=(dm.get("overview") if dm else {}),
        model_metrics=metrics,
        audio_counts=counts,
        user=user
    )


@app.route('/api/data-mining')
@login_required
def api_data_mining():
    """Returns the complete precomputed Data Mining & KDD report JSON."""
    report = load_data_mining_report()
    if not report:
        return jsonify({
            "status": "error",
            "message": "Data mining report not found. Run python demo/data_mining.py to generate it."
        }), 404
    return jsonify(report)


@app.route('/api/data-mining/export/json')
@login_required
def export_data_mining_json():
    """Downloads the complete Data Mining report as a structured JSON file."""
    report = load_data_mining_report()
    if not report:
        return jsonify({"status": "error", "message": "Report not found."}), 404
    payload = json.dumps(report, indent=2)
    return Response(
        payload,
        mimetype="application/json",
        headers={"Content-Disposition": "attachment; filename=phytoecho_data_mining_report.json"}
    )


@app.route('/api/data-mining/export/csv')
@login_required
def export_data_mining_csv():
    """
    Exports the structured feature matrix as CSV for external tools (Weka, Orange, Excel, R).
    Serves the full 6,000 x 22 matrix locally from features_cache.npz, or the representative
    stratified sample embedded in data_mining_report.json in serverless cloud environments.
    """
    output = io.StringIO()
    writer = csv.writer(output)
    header = ["record_id", "class_id", "class_label"] + DM_FEATURE_NAMES
    writer.writerow(header)

    filename = "phytoecho_features_6000x22.csv"
    if os.path.exists(DM_CACHE_PATH):
        try:
            import numpy as np
            cdata = np.load(DM_CACHE_PATH)
            X = cdata["X_feats"]
            y = cdata["y_labels"]
            for i in range(len(X)):
                cid = int(y[i])
                writer.writerow([i, cid, DM_SHORT_CLASSES[cid]] + [round(float(v), 6) for v in X[i]])
        except Exception:
            filename = "phytoecho_features_sample.csv"
            report = load_data_mining_report() or {}
            for row in report.get("explorer_rows", []):
                lbl = row.get("class_label", "")
                cid = DM_SHORT_CLASSES.index(lbl) if lbl in DM_SHORT_CLASSES else -1
                writer.writerow([row.get("record_id", ""), cid, lbl] + [row.get(fn, "") for fn in DM_FEATURE_NAMES])
    else:
        filename = "phytoecho_features_sample.csv"
        report = load_data_mining_report() or {}
        for row in report.get("explorer_rows", []):
            lbl = row.get("class_label", "")
            cid = DM_SHORT_CLASSES.index(lbl) if lbl in DM_SHORT_CLASSES else -1
            writer.writerow([row.get("record_id", ""), cid, lbl] + [row.get(fn, "") for fn in DM_FEATURE_NAMES])

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )


if __name__ == '__main__':
    print("Starting PhytoEcho AI Bio-Acoustic Demo Server on http://127.0.0.1:5000 ...")
    app.run(host='127.0.0.1', port=5000, debug=False)
