import pandas as pd
import numpy as np
import os
import plotly.graph_objects as go
import model
from flask import Flask, render_template, session, flash,redirect,request,url_for
from datetime import datetime, timedelta
from werkzeug.security import generate_password_hash, check_password_hash
import model
import sqlite3
app = Flask(__name__)
DATABASE = 'users.db'
app.secret_key = 'your_secret_key'  # Needed for flashing messages
def init_db():
    """Create users table if it doesn't exist."""
    with sqlite3.connect(DATABASE) as conn:
        cursor = conn.cursor()
        cursor.execute('''CREATE TABLE IF NOT EXISTS users (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            full_name TEXT NOT NULL,
                            email TEXT UNIQUE NOT NULL,
                            username TEXT UNIQUE NOT NULL,
                            password TEXT NOT NULL
                          )''')
        conn.commit()

init_db()  # Initialize the database

app.secret_key = os.urandom(24)

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        full_name = request.form['full_name']
        email = request.form['email']
        username = request.form['username']
        password = request.form['password']
        confirm_password = request.form['confirm_password']

        # Validate password match
        if password != confirm_password:
            flash('Passwords do not match!', 'danger')
            return redirect(url_for('signup'))

        # Hash password
        hashed_password = generate_password_hash(password)

        # Store user in the database
        try:
            with sqlite3.connect(DATABASE) as conn:
                cursor = conn.cursor()
                cursor.execute("INSERT INTO users (full_name, email, username, password) VALUES (?, ?, ?, ?)",
                               (full_name, email, username, hashed_password))
                conn.commit()
                flash('Account created successfully! You can now log in.', 'success')
                return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash('Username or email already exists!', 'danger')
            return redirect(url_for('signup'))

    return render_template('signup.html')

# Login Route
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        # Check user in database
        with sqlite3.connect(DATABASE) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT password FROM users WHERE username = ?", (username,))
            result = cursor.fetchone()

            if result and check_password_hash(result[0], password):
                session['username'] = username
                flash('Login successful!', 'success')
                return redirect(url_for('index'))
            else:
                flash('Invalid username or password!', 'danger')

    return render_template('login.html')


# Dummy Home Route (After login)
@app.route('/')
def index():
    if 'username' in session:
        return  render_template('index.html')
    else:
        return redirect(url_for('login'))


@app.route('/train_model_nav')
def train_model_nav():
    return render_template('train.html')

@app.route('/energy_forcasting_nav')
def energy_forcasting_nav():
    return render_template('test.html')

@app.route('/train_model', methods=['POST'])
def train_model():
    if request.method == 'POST':
        building =  request.form['building']
        model.train(building)
        return render_template('result.html',building=building)
    else:
        return render_template('train.html')  

@app.route('/energy_forcasting', methods=['POST'])
def energy_forcasting():
    if request.method == 'POST':
        try:
            # Get form data
            building = request.form['building']
            date_ = request.form['start_date']
            n_days = request.form['number_of_days']
            building_path = os.path.join('static', building)

            # Check if model folder exists
            if not os.path.exists(building_path):
                flash(f'Model not trained for {building}. Please train the model first.', 'danger')
                return redirect(url_for('train_model_nav'))  # 👈 use redirect here

            # If model exists, make prediction
            prediction = model.forcast(building, date_, n_days)
            return render_template('future_result.html',
                                   building=building,
                                   date_=date_,
                                   n_days=n_days,
                                   prediction_result=prediction)

        except Exception as e:
            # flash(f'Error: {str(e)}', 'danger')
            return redirect(url_for('index'))  # fallback route


@app.route('/logout')
def logout():
    session.pop('username', None)
    flash('Logged out successfully!')
    return redirect(url_for('login'))


if __name__ == "__main__":
    app.run()
