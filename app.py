"""
Flask application for Knee Alignment Analysis
"""
import os
import uuid
import threading
from flask import Flask, render_template, request, redirect, url_for, session, jsonify, send_from_directory
from werkzeug.utils import secure_filename
import numpy as np
from Pipeline import process_knee_xray, visualize_landmarks, visualize_lines
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend

app = Flask(__name__)
app.secret_key = os.urandom(24)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['RESULTS_FOLDER'] = 'static/results'
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max file size

# Create necessary directories
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULTS_FOLDER'], exist_ok=True)

# Store processing status
processing_status = {}

ALLOWED_EXTENSIONS = {'nii', 'nii.gz'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS or \
           filename.endswith('.nii.gz')

def process_xray_task(file_path, side, task_id):
    """Process X-ray in background thread"""
    try:
        processing_status[task_id] = {'status': 'processing', 'progress': 5}
        
        # Simulate progress updates
        def update_progress(value):
            if task_id in processing_status:
                processing_status[task_id]['progress'] = value
        
        update_progress(10)
        
        # Process the X-ray (this will take most of the time)
        landmarks, angles, img_reoriented = process_knee_xray(file_path, side)
        update_progress(90)
        
        # Save visualizations
        result_image_path = os.path.join(app.config['RESULTS_FOLDER'], f'{task_id}_result.png')
        visualize_landmarks(img_reoriented, landmarks, save_path=result_image_path)
        
        lines_image_path = os.path.join(app.config['RESULTS_FOLDER'], f'{task_id}_lines.png')
        visualize_lines(img_reoriented, landmarks, save_path=lines_image_path)
        update_progress(100)
        
        # Store results
        processing_status[task_id] = {
            'status': 'complete',
            'progress': 100,
            'angles': angles,
            'image_path': f'results/{task_id}_result.png',
            'lines_image_path': f'results/{task_id}_lines.png'
        }
        
        # Clean up uploaded file
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
        except:
            pass
        
    except Exception as e:
        processing_status[task_id] = {
            'status': 'error',
            'progress': 0,
            'error': str(e)
        }

@app.route('/')
def index():
    """Homepage with file upload form"""
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle file upload and start processing"""
    if 'file' not in request.files:
        return redirect(url_for('index'))
    
    file = request.files['file']
    side = request.form.get('side', 'R').upper()
    
    if file.filename == '':
        return redirect(url_for('index'))
    
    if file and allowed_file(file.filename):
        # Generate unique task ID
        task_id = str(uuid.uuid4())
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], f'{task_id}_{filename}')
        file.save(file_path)
        
        # Start processing in background thread
        thread = threading.Thread(target=process_xray_task, args=(file_path, side, task_id))
        thread.daemon = True
        thread.start()
        
        # Store task ID in session
        session['task_id'] = task_id
        
        return redirect(url_for('loading'))
    
    return redirect(url_for('index'))

@app.route('/loading')
def loading():
    """Loading page with progress bar"""
    if 'task_id' not in session:
        return redirect(url_for('index'))
    return render_template('loading.html')

@app.route('/status')
def status():
    """Check processing status"""
    if 'task_id' not in session:
        return jsonify({'error': 'No task ID'}), 400
    
    task_id = session['task_id']
    
    if task_id not in processing_status:
        return jsonify({'status': 'pending', 'progress': 0})
    
    return jsonify(processing_status[task_id])

@app.route('/results')
def results():
    """Results page"""
    if 'task_id' not in session:
        return redirect(url_for('index'))
    
    task_id = session['task_id']
    
    if task_id not in processing_status:
        return redirect(url_for('loading'))
    
    status_data = processing_status[task_id]
    
    if status_data['status'] == 'error':
        return render_template('error.html', error=status_data.get('error', 'Unknown error'))
    
    if status_data['status'] != 'complete':
        return redirect(url_for('loading'))
    
    return render_template('results.html', 
                         angles=status_data['angles'],
                         image_path=status_data['image_path'],
                         lines_image_path=status_data['lines_image_path'])

@app.route('/static/results/<filename>')
def serve_result_image(filename):
    """Serve result images"""
    return send_from_directory(app.config['RESULTS_FOLDER'], filename)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)

