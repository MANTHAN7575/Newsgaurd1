#!/usr/bin/env python3
import sys
import os
import subprocess

try:
    from dotenv import load_dotenv
    import google.generativeai as genai
    from flask import Flask, request, render_template, redirect, url_for, session, flash
    import pickle
    from pathlib import Path
    import logging
    from logging.handlers import RotatingFileHandler
    import psycopg2
    from psycopg2.extras import RealDictCursor
    import pandas as pd
    from sklearn.pipeline import Pipeline
    from sklearn.model_selection import train_test_split
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    import requests
    from werkzeug.security import generate_password_hash, check_password_hash
    from flask_sqlalchemy import SQLAlchemy
    from urllib.parse import quote_plus

except ImportError as e:
    print(f"❌ Import Error: {e}")
    print("🔧 Please ensure all packages are installed correctly.")
    print("Run: pip install -r requirements.txt")
    sys.exit(1)

gemini_cache = {}

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
MEDIASTACK_API_KEY = os.getenv("MEDIASTACK_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("❌ GEMINI_API_KEY not found in .env file")

genai.configure(api_key=GEMINI_API_KEY)
# 🔒 LOCKED, STABLE GEMINI MODEL (DO NOT CHANGE)
gemini_model = genai.GenerativeModel("gemini-2.5-flash")

# === Load ML Models (Option A) ===
with open("models/svm_model.pkl", "rb") as f:
    svm_model = pickle.load(f)

with open("models/lr_model.pkl", "rb") as f:
    lr_model = pickle.load(f)

print("✅ SVM & Logistic Regression models loaded")


# === Load environment variables ===
load_dotenv()
POSTGRES_USER = os.getenv("POSTGRES_USER", "postgres")
POSTGRES_PASS = os.getenv("POSTGRES_PASS", "2004")
POSTGRES_DB = os.getenv("POSTGRES_DB", "Newsdatabase")
POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
POSTGRES_PORT = os.getenv("POSTGRES_PORT", "5432")
SECRET_KEY = os.getenv("SECRET_KEY", "my-secret")

# URL encode the password to handle special characters like @
POSTGRES_PASS_ENCODED = quote_plus(POSTGRES_PASS)

# === Project directories ===
current_dir = Path(__file__).resolve().parent
template_dir = os.path.join(current_dir, 'templates')
static_dir = os.path.join(current_dir, 'static')
data_dir = os.path.join(current_dir, 'data')

# === Flask App Setup ===
app = Flask(__name__, template_folder=template_dir, static_folder=static_dir)
app.secret_key = SECRET_KEY
app.config['SQLALCHEMY_DATABASE_URI'] = f"postgresql://{POSTGRES_USER}:{POSTGRES_PASS_ENCODED}@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}"
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# === Logging ===
log_dir = os.path.join(current_dir, 'logs')
os.makedirs(log_dir, exist_ok=True)
file_handler = RotatingFileHandler(os.path.join(log_dir, 'app.log'), maxBytes=10240, backupCount=10)
file_handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s: %(message)s'))
app.logger.addHandler(file_handler)
app.logger.setLevel(logging.INFO)


# === Helper: PostgreSQL Connection with Error Handling ===
def create_database_if_not_exists():
    """Create database if it doesn't exist using PostgreSQL connection."""
    try:
        # Connect to default postgres database first
        conn = psycopg2.connect(
            host=POSTGRES_HOST,
            port=POSTGRES_PORT,
            user=POSTGRES_USER,
            password=POSTGRES_PASS,
            database="postgres"  # Connect to default postgres database
        )
        conn.autocommit = True
        cursor = conn.cursor()
        
        # Check if database exists
        cursor.execute(f"SELECT 1 FROM pg_catalog.pg_database WHERE datname = '{POSTGRES_DB}'")
        exists = cursor.fetchone()
        
        if not exists:
            cursor.execute(f'CREATE DATABASE "{POSTGRES_DB}"')
            print(f"✅ Database '{POSTGRES_DB}' created successfully!")
        else:
            print(f"✅ Database '{POSTGRES_DB}' already exists!")
        
        cursor.close()
        conn.close()
        return True
        
    except psycopg2.Error as e:
        print(f"❌ Error creating PostgreSQL database: {e}")
        print("\n🔧 PostgreSQL Setup Instructions:")
        print("="*60)
        print("1. Make sure PostgreSQL is installed and running")
        print("2. Open pgAdmin or psql command line")
        print("3. Connect with your credentials:")
        print(f"   Host: {POSTGRES_HOST}")
        print(f"   Port: {POSTGRES_PORT}")
        print(f"   Username: {POSTGRES_USER}")
        print(f"   Password: {POSTGRES_PASS}")
        print("4. Create database manually if needed:")
        print(f"   CREATE DATABASE \"{POSTGRES_DB}\";")
        print("="*60)
        return False

def get_db_connection():
    """Get PostgreSQL database connection with comprehensive error handling."""
    try:
        return psycopg2.connect(
            host=POSTGRES_HOST,
            port=POSTGRES_PORT,
            user=POSTGRES_USER,
            password=POSTGRES_PASS,
            database=POSTGRES_DB
        )
    except psycopg2.Error as e:
        error_code = e.pgcode if hasattr(e, 'pgcode') else 'Unknown'
        if "could not connect to server" in str(e):
            print("❌ PostgreSQL Connection Error: PostgreSQL server is not running!")
            print("🔧 Solutions:")
            print("   1. Start PostgreSQL service")
            print("   2. Check if PostgreSQL is running on port 5432")
            print("   3. Verify server is installed and configured")
        elif "database" in str(e) and "does not exist" in str(e):
            print(f"❌ Database '{POSTGRES_DB}' does not exist!")
            print("🔧 Creating database automatically...")
            if create_database_if_not_exists():
                # Try connecting again after creating database
                return psycopg2.connect(
                    host=POSTGRES_HOST,
                    port=POSTGRES_PORT,
                    user=POSTGRES_USER,
                    password=POSTGRES_PASS,
                    database=POSTGRES_DB
                )
        elif "authentication failed" in str(e):
            print("❌ Authentication failed! Check PostgreSQL username/password")
            print("🔧 Verify these credentials:")
            print(f"   Username: {POSTGRES_USER}")
            print(f"   Password: {POSTGRES_PASS}")
            print("🔧 Update your .env file with correct credentials:")
            print("   POSTGRES_USER=postgres")
            print("   POSTGRES_PASS=manthan@2004")
        else:
            print(f"❌ PostgreSQL Error ({error_code}): {e}")
        raise

def safe_db_operation(operation_func, *args, **kwargs):
    """Safely execute database operations with error handling."""
    try:
        return operation_func(*args, **kwargs)
    except Exception as e:
        app.logger.error(f"DB Operation Error: {e}")
        return None

# === Helper: Insert Prediction ===

def insert_prediction(user_id, news_text, prediction, confidence, final_verdict):
     # 🔧 FIX: convert NumPy → Python float
    confidence = float(confidence)
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO user_predictions (user_id, news_text, prediction, confidence, final_verdict)
        VALUES (%s, %s, %s, %s, %s)
        """,
        (user_id, news_text, prediction, confidence, final_verdict)
    )
    conn.commit()
    cursor.close()
    conn.close()

# === Helper: NewsAPI Fetch ===

def gemini_fact_analysis(text):
    if text in gemini_cache:
        return gemini_cache[text]

    response = gemini_model.generate_content(text)
    result = response.text.strip()

    gemini_cache[text] = result
    return result


def gemini_detailed_explanation(news_text):
    if news_text in gemini_cache:
        return gemini_cache[news_text]

    prompt = f"""
The user submitted the following news:

\"\"\"{news_text}\"\"\" 

Explain what this news is about in a neutral, factual way.
Do not invent sources.
Do not claim live verification.
Give general context and caution if needed.
"""

    response = gemini_model.generate_content(prompt)
    result = response.text.strip()

    gemini_cache[news_text] = result
    return result

def expand_short_news_with_gemini(text):
    prompt = f"""
Expand the following headline into a neutral factual paragraph (60–80 words).

Headline:
{text}
"""

    response = gemini_model.generate_content(prompt)
    return response.text.strip()

def analyze_gemini_sentiment(gemini_text):
    text = gemini_text.lower()

    plausible_keywords = [
        "plausible", "consistent", "appears accurate", "generally aligns",
        "no obvious contradictions", "credible"
    ]

    doubtful_keywords = [
        "contradict", "unlikely", "not supported", "inconsistent",
        "misleading", "false", "no evidence"
    ]

    for word in doubtful_keywords:
        if word in text:
            return "doubtful"

    for word in plausible_keywords:
        if word in text:
            return "plausible"

    return "unknown"

def is_valid_news_input(text):
    if not text:
        return False
    return len(text.strip().split()) >= 25

def looks_like_neutral_real_news(text):
    neutral_keywords = [
        "officials said",
        "according to",
        "announced",
        "launched",
        "reported",
        "confirmed",
        "statement",
        "press release",
        "company said",
        "government said",
        "mission",
        "satellite",
        "launch",
        "technology update"
    ]

    text_lower = text.lower()
    matches = sum(1 for kw in neutral_keywords if kw in text_lower)

    return matches >= 2

def looks_like_opinion(text):
    opinion_words = [
        "i think",
        "in my opinion",
        "many believe",
        "experts believe",
        "it seems",
        "may cause"
    ]
    text = text.lower()
    return any(word in text for word in opinion_words)

def fetch_mediastack_articles(query):
    try:
        params = {
            "access_key": MEDIASTACK_API_KEY,
            "keywords": query,
            "languages": "en",
            "limit": 5,
            "sort": "relevancy"
        }

        response = requests.get(
            "http://api.mediastack.com/v1/news",
            params=params,
            timeout=10
        )

        data = response.json()

        if "data" not in data:
            return []

        articles = []
        for item in data["data"]:
            articles.append({
                "title": item.get("title"),
                "description": item.get("description"),
                "url": item.get("url"),
                "source": item.get("source"),
                "published_at": item.get("published_at")
            })

        return articles

    except Exception as e:
        print("MediaStack error:", e)
        return []

def verify_with_mediastack(text):
    query = " ".join(text.split()[:6])  # short flexible query

    try:
        response = requests.get(
            "http://api.mediastack.com/v1/news",
            params={
                "access_key": MEDIASTACK_API_KEY,
                "keywords": query,
                "languages": "en",
                "limit": 5
            },
            timeout=5
        )

        data = response.json()
        articles = data.get("data", [])

        if articles:
            return "Aligned with trusted sources"
        else:
            return "No live sources found"

    except Exception as e:
        print("MediaStack error:", e)
        return "Live source verification unavailable"

# === Flask Routes ===
@app.route('/')
def index():
    return render_template("index.html")

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        
        if not username or not email or not password:
            flash("Please fill in all fields.")
            return render_template("register.html")
        
        # Validate username length
        if len(username) < 3:
            flash("Username must be at least 3 characters long.")
            return render_template("register.html")
        
        # Validate password length
        if len(password) < 6:
            flash("Password must be at least 6 characters long.")
            return render_template("register.html")

        try:
            conn = get_db_connection()
            cursor = conn.cursor()
            
            # Check if username already exists
            cursor.execute("SELECT id FROM users WHERE username = %s", (username,))
            if cursor.fetchone():
                flash("Username already exists. Please choose a different username.")
                cursor.close()
                conn.close()
                return render_template("register.html")
            
            # Check if email already exists
            cursor.execute("SELECT id FROM users WHERE email = %s", (email,))
            if cursor.fetchone():
                flash("Email already exists. Please use a different email.")
                cursor.close()
                conn.close()
                return render_template("register.html")
            
            # Insert new user with hashed password
            hashed_password = generate_password_hash(password)
            cursor.execute("INSERT INTO users (username, email, password) VALUES (%s, %s, %s)",
                           (username, email, hashed_password))
            conn.commit()
            cursor.close()
            conn.close()
            
            flash("Registration successful! Please log in with your username and password.")
            return redirect(url_for('login'))
            
        except psycopg2.Error as e:
            flash("Database error occurred. Please try again.")
            app.logger.error(f"Registration error: {e}")
        except Exception as e:
            flash("An error occurred during registration. Please try again.")
            app.logger.error(f"Registration error: {e}")
    
    return render_template("register.html")

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        if not username or not password:
            flash("Please enter both username and password.")
            return render_template("login.html")

        try:
            conn = get_db_connection()
            cursor = conn.cursor(cursor_factory=RealDictCursor)
            
            # Find user by username
            cursor.execute("SELECT * FROM users WHERE username = %s", (username,))
            user = cursor.fetchone()
            cursor.close()
            conn.close()

            if user and check_password_hash(user['password'], password):
                # Successful login
                session['user_id'] = user['id']
                session['username'] = user['username']
                session['email'] = user['email']
                
                flash(f"Welcome back, {user['username']}!")
                return redirect(url_for('index'))
            else:
                flash("Invalid username or password. Please try again.")
                
        except psycopg2.Error as e:
            flash("Database error occurred. Please try again.")
            app.logger.error(f"Login error: {e}")
        except Exception as e:
            flash("An error occurred during login. Please try again.")
            app.logger.error(f"Login error: {e}")
    
    return render_template("login.html")

@app.route('/logout')
def logout():
    username = session.get('username', 'User')
    session.clear()
    flash(f"Goodbye, {username}! You have been logged out successfully.")
    return redirect(url_for('login'))

@app.route('/predict', methods=['POST'])
def predict():
    if 'user_id' not in session:
        flash("Please log in to make predictions.")
        return redirect(url_for('login'))

    news_text = request.form.get('news_text')

    # 1️⃣ Check empty input FIRST
    if not news_text:
        return render_template(
            "index.html",
            error="Please enter news text."
        )

    # 2️⃣ Expand short input using Gemini
    word_count = len(news_text.split())
    expanded_text = news_text

    if word_count < 25:
        expanded_text = expand_short_news_with_gemini(news_text)

    # 3️⃣ Validate AFTER expansion
    if not is_valid_news_input(expanded_text):
        return render_template(
            "index.html",
            error="Please enter a complete news article (minimum 25 words)."
        )

    # 4️⃣ ML Prediction (use expanded text)

    # 🔹 1️⃣ PREDICTION — Linear SVM
    svm_vector = svm_model.named_steps["tfidf"].transform([expanded_text])
    prediction = svm_model.named_steps["clf"].predict(svm_vector)[0]

# 🔹 2️⃣ CONFIDENCE — Logistic Regression
    lr_vector = lr_model.named_steps["tfidf"].transform([expanded_text])
    lr_proba = lr_model.named_steps["clf"].predict_proba(lr_vector)[0]

    confidence = round(max(lr_proba) * 100, 2)


    # 5️⃣ Gemini explanation (use original text)
    gemini_analysis = gemini_fact_analysis(news_text)
    
    # 🔹 Hybrid decision logic
    gemini_verdict = analyze_gemini_sentiment(gemini_analysis)

    live_verification = verify_with_mediastack(news_text)

    def contains_trusted_entities(text):
     trusted_entities = [
        "isro", "nasa", "who", "united nations",
        "government", "ministry", "apple", "google",
        "microsoft", "space agency", "research organisation"
    ]
     text = text.lower()
     return any(entity in text for entity in trusted_entities)

    # 🧠 FINAL VERDICT — PRIORITY ORDER (DO NOT REORDER)

    final_verdict = "Uncertain – Verification Recommended"

# 🚨 HIGHEST PRIORITY — IMPOSSIBLE CLAIMS
    impossible_claims = [
     "six days of darkness",
     "total darkness for days",
     "cure cancer",
     "miracle cure",
     "guaranteed cure",
     "hidden cure",
     "secret cure",
     "scientists confirm earth"
]

    if any(phrase in news_text.lower() for phrase in impossible_claims):
     final_verdict = "Likely Misinformation"

# 🔥 Clickbait-style fake news
    elif any(word in news_text.lower() for word in [
     "you won't believe",
     "shocking truth",
     "revealed",
     "goes viral",
     "breaking secret",
     "this will change everything"
]) and confidence >= 60:
     final_verdict = "Likely Misinformation"

# ✅ Live source confirmation
    elif "Aligned with trusted sources" in live_verification:
     final_verdict = "Likely Reliable"

# ❌ Strong ML FAKE
    elif confidence >= 70 and prediction == "FAKE":
     final_verdict = "Likely Misinformation"

# 🟢 Strong REAL signals
    elif confidence >= 65 and prediction == "REAL" and contains_trusted_entities(news_text):
     final_verdict = "Likely Reliable"

# ⚖️ Neutral real reporting
    elif confidence >= 50 and prediction == "FAKE" and looks_like_neutral_real_news(news_text):
     final_verdict = "Likely Reliable"

# 💬 Opinions
    elif looks_like_opinion(news_text):
     final_verdict = "Uncertain – Verification Recommended"

    # 6️⃣ Store prediction
    insert_prediction(
    session['user_id'],
    news_text,
    prediction,
    confidence,
    final_verdict
)


    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        final_verdict=final_verdict,
        live_verification=live_verification,
        input_text=news_text,
        gemini_analysis=gemini_analysis
    )


@app.route('/search', methods=['POST'])
def search_news():
    if 'user_id' not in session:
        flash("Please log in to search and predict.")
        return redirect(url_for('login'))

    query = request.form.get('query')
    if not query:
        return render_template("index.html", error="Enter a keyword to search.")

    # 🔹 Use MediaStack instead of GNews
    try:
        response = requests.get(
            "http://api.mediastack.com/v1/news",
            params={
                "access_key": os.getenv("MEDIASTACK_API_KEY"),
                "keywords": query,
                "languages": "en",
                "limit": 5
            },
            timeout=5
        )
        data = response.json()
        articles = data.get("data", [])
    except Exception:
        articles = []

    results = []

    for article in articles:
        title = article.get("title", "")
        url = article.get("url", "")

        if title:
            # 🔹 Prediction → SVM
            prediction = svm_model.predict([title])[0]

# 🔹 Confidence → Logistic Regression
            proba = lr_model.predict_proba([title])[0]
            confidence = round(max(proba) * 100, 2)

            insert_prediction(session['user_id'], title, prediction)
            insert_prediction(
             session['user_id'],
             title,
             prediction,
             confidence,
             "Search Result"
            )


            results.append({
                "title": title,
                "url": url,
                "prediction": prediction,
                "confidence": confidence
            })

    return render_template("index.html", search_results=results, query=query)


#@app.route('/my_predictions')
#def my_predictions():
    #if 'user_id' not in session:
        #flash("Login to view your predictions.")
        #return redirect(url_for('login'))
    
    #labels = []
    #values = []

    #conn = get_db_connection()
    #cursor = conn.cursor(cursor_factory=RealDictCursor)
    #cursor.execute("SELECT * FROM user_predictions WHERE user_id = %s ORDER BY predicted_at DESC", (session['user_id'],))
    #predictions = cursor.fetchall()
    #cursor.close()
    #conn.close()
    #return render_template(
     #"history.html",
     #labels=labels,
     #values=values
    #)

@app.route('/history')
def history():
    if 'user_id' not in session:
        flash("Please login to view history.")
        return redirect(url_for('login'))

    conn = get_db_connection()
    cursor = conn.cursor(cursor_factory=RealDictCursor)

    cursor.execute("""
        SELECT prediction, COUNT(*) as count
        FROM user_predictions
        WHERE user_id = %s
        GROUP BY prediction
    """, (session['user_id'],))

    data = cursor.fetchall()

    cursor.close()
    conn.close()

    labels = []
    values = []

    for row in data:
        labels.append(row['prediction'])
        values.append(row['count'])

    return render_template(
        "history.html",
        labels=labels,
        values=values
    )


@app.route('/news-details', methods=['POST'])
def get_news_details():
    news_text = request.form.get('news_text')

    if not news_text:
        return render_template(
            "news_details.html",
            articles=[],
            gemini_details="No news text provided."
        )

    # 1️⃣ Try MediaStack first (optional enrichment)
    articles = fetch_mediastack_articles(news_text)

    # 2️⃣ Always generate Gemini explanation
    gemini_details = gemini_detailed_explanation(news_text)

    return render_template(
        "news_details.html",
        articles=articles,
        gemini_details=gemini_details
    )


# === Error Pages ===
@app.errorhandler(404)
def not_found(e):
    return f"<h1>404 - Page Not Found</h1><p>The page you are looking for does not exist.</p><a href='{url_for('index')}'>Go Home</a>", 404

@app.errorhandler(500)
def server_error(e):
    return f"<h1>500 - Internal Server Error</h1><p>Something went wrong on our end.</p><a href='{url_for('index')}'>Go Home</a>", 500

# === Database Tables Creation ===
def create_database_tables():
    """Create necessary database tables if they don't exist."""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        # Create users table with proper constraints
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id SERIAL PRIMARY KEY,
                username VARCHAR(50) UNIQUE NOT NULL,
                email VARCHAR(100) UNIQUE NOT NULL,
                password VARCHAR(255) NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_login TIMESTAMP DEFAULT NULL
            )
        """)
        
        # Create user_predictions table
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS user_predictions (
                id SERIAL PRIMARY KEY,
                user_id INTEGER NOT NULL,
                news_text TEXT NOT NULL,
                prediction VARCHAR(10) NOT NULL,
                confidence FLOAT,
                final_verdict VARCHAR(50),
                predicted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
        """)

        # Create indexes for better performance
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_users_username ON users(username);
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_users_email ON users(email);
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_predictions_user_id ON user_predictions(user_id);
        """)
        
        conn.commit()
        cursor.close()
        conn.close()
        print("✅ PostgreSQL database tables created/verified successfully!")
        
    except Exception as e:
        print(f"❌ Error creating database tables: {e}")
        print("🔧 Manual database setup may be required.")

# Add helper function to update last login
def update_last_login(user_id):
    """Update user's last login timestamp."""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("UPDATE users SET last_login = CURRENT_TIMESTAMP WHERE id = %s", (user_id,))
        conn.commit()
        cursor.close()
        conn.close()
    except Exception as e:
        app.logger.error(f"Error updating last login: {e}")

# === Run App ===
try:
    print("🗄️ Setting up PostgreSQL database connection...")
    
    # First, ensure database exists
    create_database_if_not_exists()
    
    with app.app_context():
        print("🗄️ Setting up database tables...")
        create_database_tables()
        db.create_all()
        print("✅ Database setup completed!")
        
    if __name__ == '__main__':
        print("🚀 Starting Flask application...")
        @app.route("/test-gemini", methods=["GET", "POST"])
        def test_gemini():
         if request.method == "POST":
                text = request.form.get("news")
                analysis = gemini_fact_analysis(text)
                return render_template("index.html", gemini_analysis=analysis)
         return render_template("index.html")
    app.run(debug=True, host='0.0.0.0', port=int(os.environ.get('PORT', 5000)))
        
except Exception as e:
    print(f"❌ Application startup error: {e}")
    print("\n🔧 Manual Steps for PostgreSQL:")
    print("1. Make sure PostgreSQL is installed and running")
    print("2. Open pgAdmin or connect via psql")
    print("3. Create database manually if needed:")
    print(f"   CREATE DATABASE \"{POSTGRES_DB}\";")
    print("4. Restart the application")
