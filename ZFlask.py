# app.py
from flask import Flask, render_template, request, jsonify, session
from flask_sqlalchemy import SQLAlchemy
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
import os
import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
from dotenv import load_dotenv
import bleach
from datetime import datetime
import logging
from collections import defaultdict

# Initialize Flask app
app = Flask(__name__)
app.secret_key = os.getenv('FLASK_SECRET_KEY', 'dev-secret-key')

# Configuration
class Config:
    DEBUG = False
    TESTING = False
    SQLALCHEMY_DATABASE_URI = os.getenv('DATABASE_URL', 'sqlite:///purchasing.db')
    SQLALCHEMY_TRACK_MODIFICATIONS = False

app.config.from_object(Config)
db = SQLAlchemy(app)

# Rate limiting
limiter = Limiter(
    app=app,
    key_func=get_remote_address,
    default_limits=["200 per day", "50 per hour"]
)

# Constants
MODEL_NAME = "paraphrase-MiniLM-L6-v2"
DIMENSION = 384
GEMINI_MODEL = "gemini-1.5-flash"
DATA_FILE = "purchasing_orders.csv"

# Initialize components
load_dotenv()
genai.configure(api_key=os.getenv("API_KEY"))
model = SentenceTransformer(MODEL_NAME)
llm = genai.GenerativeModel(GEMINI_MODEL)

# Database Models
class PurchaseOrder(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    po_id = db.Column(db.String(20), unique=True)
    vendor = db.Column(db.String(100))
    date = db.Column(db.Date)
    item = db.Column(db.String(100))
    quantity = db.Column(db.Integer)
    delivery_date = db.Column(db.Date)
    delay_days = db.Column(db.Integer)
    status = db.Column(db.String(20))
    category = db.Column(db.String(50))

# Utility Functions
def create_sample_data():
    """Generate extended sample purchasing orders"""
    delays = [
        0, 2, 5, 7, 10,  # Jan
        1, 3, 6, 8, 0,    # Feb
        4, 2, 9, 0, 5,    # March
        7, 1, 12, 3, 0,   # Additional variations
        6, 4, 8, 2, 11,
        0, 5, 3, 7, 4
    ]

    sample_data = pd.DataFrame({
        "PO_ID": [f"10{i:02d}" for i in range(1, 31)],
        "Vendor": ["Vendor " + chr(65 + i%10) for i in range(30)],
        "Date": [f"2024-{month:02d}-{day:02d}" 
                for month, day in zip(
                    [1]*10 + [2]*10 + [3]*10,
                    list(range(1, 11)) * 3
                )],
        "Item": [
            "Plastic Resin", "ABS Pellets", "PC Granules",
            "Nylon Fibers", "PET Chips", "PP Compounds",
            "PVC Powder", "HDPE Granules", "LDPE Film",
            "Polycarbonate Sheets"
        ] * 3,
        "Quantity": [i * 150 for i in range(1, 31)],
        "Delivery_Date": [
            f"2024-{month:02d}-{day + delays[i] + 5:02d}" 
            for i, (month, day) in enumerate(zip(
                [1]*10 + [2]*10 + [3]*10,
                list(range(1, 11)) * 3
            ))
        ],
        "Delay_Days": delays
    })
    
    # Add status and category
    sample_data['Status'] = np.where(sample_data['Delay_Days'] == 0, 'On Time',
                                   np.where(sample_data['Delay_Days'] <= 3, 'Minor Delay',
                                           'Major Delay'))
    sample_data['Category'] = pd.cut(sample_data['Quantity'],
                                   bins=[0, 1000, 5000, float('inf')],
                                   labels=['Small', 'Medium', 'Large'])
    
    sample_data.to_csv(DATA_FILE, index=False)

def initialize_database():
    """Initialize database with sample data"""
    with app.app_context():
        db.create_all()
        
        if PurchaseOrder.query.count() == 0:
            if not os.path.exists(DATA_FILE):
                create_sample_data()
            
            df = pd.read_csv(DATA_FILE)
            for _, row in df.iterrows():
                po = PurchaseOrder(
                    po_id=row['PO_ID'],
                    vendor=row['Vendor'],
                    date=datetime.strptime(row['Date'], '%Y-%m-%d').date(),
                    item=row['Item'],
                    quantity=row['Quantity'],
                    delivery_date=datetime.strptime(row['Delivery_Date'], '%Y-%m-%d').date(),
                    delay_days=row['Delay_Days'],
                    status=row['Status'],
                    category=row['Category']
                )
                db.session.add(po)
            db.session.commit()

def text_to_chunks():
    """Convert database records to text chunks"""
    pos = PurchaseOrder.query.all()
    return [
        f"PO {po.po_id} | Vendor: {po.vendor} | Item: {po.item} "
        f"| Qty: {po.quantity} | Ordered: {po.date} "
        f"| Delivery: {po.delivery_date} | Delay: {po.delay_days} days "
        f"| Status: {po.status} | Category: {po.category}"
        for po in pos
    ]

def build_index(chunks, model):
    """Create FAISS index from text chunks"""
    embeddings = model.encode(chunks)
    index = faiss.IndexFlatL2(DIMENSION)
    index.add(np.array(embeddings).astype('float32'))
    return index

@limiter.limit("10 per minute")
def semantic_search(query, model, index, chunks, top_k=15):
    """Retrieve relevant context chunks"""
    query_embedding = model.encode([query])
    distances, indices = index.search(query_embedding, top_k)
    return [chunks[i] for i in indices[0]]

def generate_answer(query, context, model):
    """Use Gemini to generate final answer"""
    prompt = f"""Analyze this purchasing order data and answer the question.
    
    Context:
    {''.join(context)}

    Question: {query}
    
    Answer clearly using the provided data. Highlight vendor names and delay days.
    Include relevant statistics if appropriate.
    """
    
    try:
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        logging.error(f"Error generating answer: {str(e)}")
        return "Sorry, I encountered an error processing your request."

# Conversation state management
conversation_context = defaultdict(dict)

# Routes
@app.route("/")
def home():
    return render_template("Zinterface.html")

@app.route("/ask", methods=["POST"])
@limiter.limit("10 per minute")
def ask():
    try:
        query = bleach.clean(request.form["query"])
        session_id = session.get('session_id', 'default')
        
        # Maintain conversation context
        prev_context = conversation_context[session_id].get("context", [])
        
        # Retrieve context
        full_query = f"{conversation_context[session_id].get('last_query', '')} {query}"
        context = semantic_search(full_query, model, index, chunks)
        
        # Generate answer
        answer = generate_answer(query, context + prev_context, llm)
        
        # Update context
        conversation_context[session_id] = {
            "last_query": query,
            "context": context
        }
        
        return jsonify({
            "answer": answer,
            "context": context,
            "session_id": session_id
        })
    except Exception as e:
        logging.error(f"Error in ask endpoint: {str(e)}")
        return jsonify({"error": "An error occurred"}), 500

@app.route("/api/analytics/delays")
def delay_analytics():
    try:
        vendors = db.session.query(PurchaseOrder.vendor).distinct().all()
        results = []
        for vendor in vendors:
            avg_delay = db.session.query(
                db.func.avg(PurchaseOrder.delay_days)
            ).filter(PurchaseOrder.vendor == vendor[0]).scalar()
            results.append({
                "vendor": vendor[0],
                "avg_delay": round(avg_delay, 2) if avg_delay else 0
            })
        
        return jsonify({
            "labels": [r['vendor'] for r in results],
            "values": [r['avg_delay'] for r in results]
        })
    except Exception as e:
        logging.error(f"Error in delay analytics: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route("/api/analytics/volumes")
def volume_analytics():
    try:
        monthly_data = db.session.query(
            db.func.strftime('%Y-%m', PurchaseOrder.date),
            db.func.sum(PurchaseOrder.quantity)
        ).group_by(db.func.strftime('%Y-%m', PurchaseOrder.date)).all()
        
        return jsonify({
            "labels": [data[0] for data in monthly_data],
            "values": [data[1] for data in monthly_data]
        })
    except Exception as e:
        logging.error(f"Error in volume analytics: {str(e)}")
        return jsonify({"error": str(e)}), 500

# Error handlers
@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Not found"}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({"error": "Internal server error"}), 500

# Initialize application
if __name__ == "__main__":
    with app.app_context():
        initialize_database()
        chunks = text_to_chunks()
        index = build_index(chunks, model)
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    app.run(debug=True)