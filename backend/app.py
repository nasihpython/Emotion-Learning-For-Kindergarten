"""
Flask Backend Server for Emotion Dashboard
Provides video streaming, WebSocket emotion updates, and child management
"""
import cv2
import sys
import time
import threading
import base64
import csv
import io
import numpy as np
import requests
from datetime import datetime
from flask import Flask, Response, jsonify, request
from flask_socketio import SocketIO
from flask_cors import CORS

# Fix Windows console encoding
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except:
        pass

from emotion_detector import EmotionDetector
from child_manager import get_child_manager

app = Flask(__name__)
# Allow CORS for all domains (needed for ngrok/external access)
CORS(app, resources={r"/*": {"origins": "*"}})
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# Global instances
camera = None
camera_lock = threading.Lock()
detector = None
emotion_thread_running = False
last_emotion = "neutral"
last_response = None
last_frame = None
frame_lock = threading.Lock()

def get_camera():
    global camera
    if camera is None or not camera.isOpened():
        print("Initializing camera...")
        # Add delay to allow Windows to release camera handles
        time.sleep(2)
        
        # Try simple open first (let OpenCV choose)
        camera = cv2.VideoCapture(0)
        if camera.isOpened():
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            print(f"Camera opened with backend: {camera.getBackendName()}")
        else:
            # Try specific backends if simple open failed
            for backend in [cv2.CAP_DSHOW, cv2.CAP_ANY]:
                camera = cv2.VideoCapture(0, backend)
                if camera.isOpened():
                    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    print(f"Camera opened with backend: {backend}")
                    break
            else:
                print("Warning: Could not open camera with any backend")
    return camera

def get_detector():
    global detector
    if detector is None:
        print("Initializing emotion detector...")
        detector = EmotionDetector()
        print("Emotion detector ready!")
    return detector

def frame_capture_worker():
    """Continuously captures frames in background to keep buffer fresh"""
    global last_frame, emotion_thread_running
    cam = get_camera()
    
    while emotion_thread_running:
        try:
            with camera_lock:
                if cam and cam.isOpened():
                    ret, frame = cam.read()
                    if ret and frame is not None:
                        with frame_lock:
                            last_frame = frame.copy()
        except Exception as e:
            print(f"Frame capture error: {e}")
        time.sleep(0.03)  # ~30fps capture rate

def generate_frames():
    """Generator for MJPEG video stream"""
    global last_frame
    det = get_detector()
    
    while True:
        frame = None
        with frame_lock:
            if last_frame is not None:
                frame = last_frame.copy()
        
        if frame is None:
            # Generate a placeholder frame
            frame = create_placeholder_frame("Waiting for camera...")
        else:
            try:
                # Draw face rectangle if detected
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = det.face_cascade.detectMultiScale(gray, 1.3, 5)
                for (x, y, w, h) in faces:
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            except Exception as e:
                print(f"Face detection error: {e}")
        
        try:
            # Encode frame as JPEG
            ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ret:
                frame_bytes = buffer.tobytes()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        except Exception as e:
            print(f"Frame encoding error: {e}")
        
        time.sleep(0.033)  # ~30fps output

def create_placeholder_frame(text="Loading..."):
    """Create a placeholder frame with text"""
    import numpy as np
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:] = (50, 50, 50)  # Dark gray background
    cv2.putText(frame, text, (150, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    return frame

def emotion_worker():
    """Background worker that analyzes emotions and emits via WebSocket"""
    global emotion_thread_running, last_emotion, last_response, last_frame
    
    det = get_detector()
    manager = get_child_manager()
    last_recognized_child = None
    recognition_cooldown = 0
    
    print("Emotion worker started!")
    
    while emotion_thread_running:
        frame = None
        with frame_lock:
            if last_frame is not None:
                frame = last_frame.copy()
        
        if frame is None:
            time.sleep(0.5)
            continue
        
        try:
            # Analyze emotion
            result = det.analyze_frame(frame)
            current_emotion = result.get("emotion", "neutral")
            face_detected = result.get("face_detected", False)
            
            # Try to recognize child (with cooldown to avoid spam)
            recognized_child = None
            if face_detected and recognition_cooldown <= 0:
                child, confidence = manager.recognize_face(frame)
                if child and confidence > 0.5:
                    recognized_child = child
                    # Log attendance if new recognition
                    if last_recognized_child != child.get('id'):
                        manager.log_attendance(child['id'], current_emotion)
                        last_recognized_child = child.get('id')
                    recognition_cooldown = 10  # Wait 10 cycles before trying again
            
            recognition_cooldown = max(0, recognition_cooldown - 1)
            
            # Get personalized response
            response = det.get_emotion_response(current_emotion)
            
            # Personalize message if child is recognized
            if recognized_child:
                child_name = recognized_child.get('name', 'friend')
                response["message"] = f"Hello {child_name}! {response['message']}"
            
            emotion_data = {
                "emotion": current_emotion,
                "age": result.get("age", "--"),
                "gender": result.get("gender", "--"),
                "face_detected": face_detected,
                "message": response["message"],
                "animation": response["animation"],
                "should_speak": current_emotion != last_emotion and face_detected,
                "recognized_child": recognized_child
            }
            
            last_emotion = current_emotion
            last_response = emotion_data
            
            # Emit to all connected clients
            socketio.emit('emotion_update', emotion_data)
        except Exception as e:
            print(f"Emotion analysis error: {e}")
        
        # Wait before next analysis (3 seconds to avoid overwhelming)
        time.sleep(3)
    
    print("Emotion worker stopped.")

@app.route('/')
def index():
    return jsonify({
        "status": "running",
        "endpoints": {
            "video_feed": "/video_feed",
            "websocket": "ws://localhost:5000"
        }
    })

@app.route('/video_feed')
def video_feed():
    """Video streaming route (MJPEG - not supported on iOS Safari)"""
    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


@app.route('/video_frame')
def video_frame():
    """Single JPEG frame for iOS Safari (does not support MJPEG in img)."""
    global last_frame
    with frame_lock:
        frame = last_frame.copy() if last_frame is not None else None
    if frame is None:
        frame = create_placeholder_frame("Waiting for camera...")
    ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ret:
        frame = create_placeholder_frame("Error")
        ret, buffer = cv2.imencode('.jpg', frame)
    return Response(buffer.tobytes(), mimetype='image/jpeg')

@app.route('/api/emotion')
def get_emotion():
    """Get current emotion data (REST endpoint)"""
    global last_response
    if last_response:
        return jsonify(last_response)
    return jsonify({"emotion": "neutral", "face_detected": False})

# ==================== Child Management API ====================

@app.route('/api/children', methods=['GET'])
def get_children():
    """Get all registered children"""
    manager = get_child_manager()
    children = manager.get_all_children()
    
    # Add photo base64 to each child
    for child in children:
        child['photo_base64'] = manager.get_child_photo_base64(child['id'])
    
    return jsonify(children)

@app.route('/api/children', methods=['POST'])
def register_child():
    """Register a new child"""
    data = request.json
    if not data or 'name' not in data:
        return jsonify({"error": "Name is required"}), 400
    
    manager = get_child_manager()
    child = manager.register_child(
        name=data.get('name'),
        age=data.get('age'),
        parent_name=data.get('parent_name'),
        photo_base64=data.get('photo'),
        student_id=data.get('student_id')
    )
    
    return jsonify(child), 201

@app.route('/api/children/<child_id>', methods=['GET'])
def get_child(child_id):
    """Get a specific child"""
    manager = get_child_manager()
    child = manager.get_child(child_id)
    if not child:
        return jsonify({"error": "Child not found"}), 404
    
    child['photo_base64'] = manager.get_child_photo_base64(child_id)
    return jsonify(child)

@app.route('/api/children/<child_id>', methods=['PUT'])
def update_child(child_id):
    """Update a child's information"""
    data = request.json
    manager = get_child_manager()
    child = manager.update_child(child_id, **data)
    if not child:
        return jsonify({"error": "Child not found"}), 404
    return jsonify(child)

@app.route('/api/children/<child_id>', methods=['DELETE'])
def delete_child(child_id):
    """Delete a child"""
    manager = get_child_manager()
    success = manager.delete_child(child_id)
    if not success:
        return jsonify({"error": "Child not found"}), 404
    return jsonify({"success": True})

@app.route('/api/children/capture', methods=['POST'])
def capture_child_photo():
    """Capture a photo from the current camera frame for registration"""
    global last_frame
    data = request.json
    
    if not data or 'name' not in data:
        return jsonify({"error": "Name is required"}), 400
    
    frame = None
    with frame_lock:
        if last_frame is not None:
            frame = last_frame.copy()
    
    if frame is None:
        return jsonify({"error": "No camera frame available"}), 400
    
    manager = get_child_manager()
    child = manager.register_child(
        name=data.get('name'),
        age=data.get('age'),
        parent_name=data.get('parent_name'),
        frame=frame,
        student_id=data.get('student_id')
    )
    
    child['photo_base64'] = manager.get_child_photo_base64(child['id'])
    return jsonify(child), 201

@app.route('/api/recognize', methods=['GET'])
def recognize_current_face():
    """Try to recognize the face in the current camera frame"""
    global last_frame
    
    frame = None
    with frame_lock:
        if last_frame is not None:
            frame = last_frame.copy()
    
    if frame is None:
        return jsonify({"recognized": False, "message": "No camera frame available"})
    
    manager = get_child_manager()
    child, confidence = manager.recognize_face(frame)
    
    if child:
        return jsonify({
            "recognized": True,
            "child": child,
            "confidence": round(confidence, 2)
        })
    
    return jsonify({"recognized": False, "message": "Face not recognized"})

# ==================== Attendance API ====================

@app.route('/api/attendance', methods=['GET'])
def get_attendance():
    """Get attendance records"""
    manager = get_child_manager()
    child_id = request.args.get('child_id')
    days = int(request.args.get('days', 7))
    
    if child_id:
        records = manager.get_attendance_history(child_id, days)
    else:
        records = manager.get_attendance_history(days=days)
    
    return jsonify(records)

@app.route('/api/attendance/today', methods=['GET'])
def get_today_attendance():
    """Get today's attendance"""
    manager = get_child_manager()
    return jsonify(manager.get_attendance_today())

@app.route('/api/attendance', methods=['POST'])
def log_attendance():
    """Log attendance for a child"""
    data = request.json
    if not data or 'child_id' not in data:
        return jsonify({"error": "child_id is required"}), 400
    
    manager = get_child_manager()
    record = manager.log_attendance(
        child_id=data['child_id'],
        emotion=data.get('emotion', 'neutral')
    )
    
    return jsonify(record)

# ==================== Statistics API ====================

@app.route('/api/stats/emotions', methods=['GET'])
def get_emotion_stats():
    """Get emotion statistics"""
    manager = get_child_manager()
    child_id = request.args.get('child_id')
    days = int(request.args.get('days', 7))
    
    stats = manager.get_emotion_stats(child_id, days)
    return jsonify(stats)

@app.route('/api/stats/summary', methods=['GET'])
def get_summary_stats():
    """Get summary statistics"""
    manager = get_child_manager()
    
    children = manager.get_all_children()
    today_attendance = manager.get_attendance_today()
    emotion_stats = manager.get_emotion_stats(days=7)
    
    return jsonify({
        "total_children": len(children),
        "present_today": len(today_attendance),
        "emotion_distribution": emotion_stats
    })

@app.route('/api/import-students', methods=['POST'])
def import_students():
    """Manually trigger import from old student_db"""
    manager = get_child_manager()
    
    # Force import regardless of existing data
    initial_count = len(manager.children)
    manager._import_from_old_database()
    final_count = len(manager.children)
    
    imported = final_count - initial_count
    return jsonify({
        "success": True,
        "imported": imported,
        "total": final_count
    })

# ==================== Export API ====================

@app.route('/api/attendance/export', methods=['GET'])
def export_attendance_csv():
    """Export attendance records as CSV download"""
    manager = get_child_manager()
    days = int(request.args.get('days', 30))
    child_id = request.args.get('child_id')
    
    records = manager.get_attendance_history(child_id, days)
    
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(['Name', 'Student ID', 'Date', 'Check-in Time', 'Emotion', 'Status'])
    
    for record in records:
        emotion = record['emotions'][0]['emotion'] if record.get('emotions') else 'neutral'
        check_in = record.get('check_in_time', '')
        if check_in:
            try:
                check_in = datetime.fromisoformat(check_in).strftime('%H:%M:%S')
            except:
                pass
        writer.writerow([
            record.get('child_name', 'Unknown'),
            record.get('student_id', '--'),
            record.get('date', ''),
            check_in,
            emotion,
            record.get('status', 'Present')
        ])
    
    output.seek(0)
    return Response(
        output.getvalue(),
        mimetype='text/csv',
        headers={'Content-Disposition': f'attachment; filename=attendance_export_{datetime.now().strftime("%Y%m%d")}.csv'}
    )

# ==================== Emotion Summary per Student ====================

@app.route('/api/stats/student/<child_id>', methods=['GET'])
def get_student_emotion_summary(child_id):
    """Get detailed emotion summary for a specific student"""
    manager = get_child_manager()
    days = int(request.args.get('days', 30))
    
    child = manager.get_child(child_id)
    if not child:
        return jsonify({"error": "Student not found"}), 404
    
    records = manager.get_attendance_history(child_id, days)
    emotion_counts = manager.get_emotion_stats(child_id, days)
    
    # Calculate dominant emotion
    total = sum(emotion_counts.values()) if emotion_counts else 0
    dominant_emotion = max(emotion_counts, key=emotion_counts.get) if emotion_counts else 'neutral'
    
    # Calculate percentages
    emotion_percentages = {}
    for em, count in emotion_counts.items():
        emotion_percentages[em] = round((count / total) * 100, 1) if total > 0 else 0
    
    # Days attended
    unique_dates = set(r['date'] for r in records)
    
    return jsonify({
        "child": {
            "id": child['id'],
            "name": child['name'],
            "student_id": child.get('student_id', '--')
        },
        "summary": {
            "days_attended": len(unique_dates),
            "total_emotion_readings": total,
            "dominant_emotion": dominant_emotion,
            "dominant_percentage": emotion_percentages.get(dominant_emotion, 0)
        },
        "emotion_counts": emotion_counts,
        "emotion_percentages": emotion_percentages,
        "recent_records": records[:10]
    })

@app.route('/api/stats/all-students', methods=['GET'])
def get_all_students_summary():
    """Get emotion summary for all students (for teacher dashboard)"""
    manager = get_child_manager()
    days = int(request.args.get('days', 7))
    
    children = manager.get_all_children()
    summaries = []
    
    for child in children:
        emotion_counts = manager.get_emotion_stats(child['id'], days)
        total = sum(emotion_counts.values()) if emotion_counts else 0
        dominant = max(emotion_counts, key=emotion_counts.get) if emotion_counts else 'neutral'
        
        summaries.append({
            "id": child['id'],
            "name": child['name'],
            "student_id": child.get('student_id', '--'),
            "dominant_emotion": dominant,
            "emotion_counts": emotion_counts,
            "total_readings": total
        })
    
    return jsonify(summaries)

# ==================== Teacher Alerts ====================

# Alert thresholds (can be configured)
ALERT_CONFIG = {
    "negative_emotions": ["sad", "angry", "fear", "disgust"],
    "threshold_count": 3,  # Alert if negative emotion appears 3+ times in a session/day
    "enabled": True
}

@app.route('/api/alerts/config', methods=['GET'])
def get_alert_config():
    """Get current alert configuration"""
    return jsonify(ALERT_CONFIG)

@app.route('/api/alerts/config', methods=['PUT'])
def update_alert_config():
    """Update alert configuration"""
    data = request.json
    if 'negative_emotions' in data:
        ALERT_CONFIG['negative_emotions'] = data['negative_emotions']
    if 'threshold_count' in data:
        ALERT_CONFIG['threshold_count'] = int(data['threshold_count'])
    if 'enabled' in data:
        ALERT_CONFIG['enabled'] = bool(data['enabled'])
    return jsonify(ALERT_CONFIG)

@app.route('/api/alerts/check', methods=['GET'])
def check_alerts():
    """Check for students who need attention based on alert rules"""
    if not ALERT_CONFIG['enabled']:
        return jsonify({"alerts": [], "enabled": False})
    
    manager = get_child_manager()
    today_records = manager.get_attendance_today()
    
    alerts = []
    for record in today_records:
        negative_count = 0
        for emotion_entry in record.get('emotions', []):
            if emotion_entry.get('emotion') in ALERT_CONFIG['negative_emotions']:
                negative_count += 1
        
        if negative_count >= ALERT_CONFIG['threshold_count']:
            dominant_negative = None
            neg_counts = {}
            for em in record.get('emotions', []):
                if em.get('emotion') in ALERT_CONFIG['negative_emotions']:
                    neg_counts[em['emotion']] = neg_counts.get(em['emotion'], 0) + 1
            if neg_counts:
                dominant_negative = max(neg_counts, key=neg_counts.get)
            
            alerts.append({
                "child_id": record['child_id'],
                "child_name": record.get('child_name', 'Unknown'),
                "student_id": record.get('student_id', '--'),
                "negative_count": negative_count,
                "dominant_negative": dominant_negative,
                "message": f"{record.get('child_name', 'A student')} may need attention ({dominant_negative} detected {neg_counts.get(dominant_negative, 0)} times)"
            })
    
    return jsonify({"alerts": alerts, "enabled": True, "threshold": ALERT_CONFIG['threshold_count']})

# ==================== Admin PIN Authentication ====================

# Default admin PIN (should be changed)
ADMIN_PIN = "1234"

@app.route('/api/admin/verify', methods=['POST'])
def verify_admin_pin():
    """Verify admin PIN"""
    data = request.json
    pin = data.get('pin', '')
    
    if pin == ADMIN_PIN:
        return jsonify({"success": True})
    return jsonify({"success": False, "error": "Invalid PIN"}), 401

@app.route('/api/admin/change-pin', methods=['POST'])
def change_admin_pin():
    """Change admin PIN (requires current PIN)"""
    global ADMIN_PIN
    data = request.json
    current_pin = data.get('current_pin', '')
    new_pin = data.get('new_pin', '')
    
    if current_pin != ADMIN_PIN:
        return jsonify({"success": False, "error": "Current PIN is incorrect"}), 401
    
    if len(new_pin) < 4:
        return jsonify({"success": False, "error": "PIN must be at least 4 characters"}), 400
    
    ADMIN_PIN = new_pin
    return jsonify({"success": True, "message": "PIN changed successfully"})

# ============== OLLAMA AI CHAT ==============
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2"  # Default model, can be changed

# System prompt to make Robo kid-friendly
ROBO_SYSTEM_PROMPT = """You are Robo, a friendly and fun robot assistant for children in a classroom. 
Your personality:
- Cheerful, encouraging, and patient
- Use simple words that kids can understand
- Keep answers SHORT (2-3 sentences max)
- Be playful and add fun facts when relevant
- Never say anything scary or inappropriate
- If you don't know something, say "Hmm, I'm not sure about that! Let's ask a teacher."
- Encourage learning and curiosity
- Use emojis occasionally to be more expressive

Remember: You're talking to young children (ages 4-10), so keep everything age-appropriate and fun!"""

# Conversation history for context (per session, simple version)
conversation_history = []
MAX_HISTORY = 10

@app.route('/api/ai/chat', methods=['POST'])
def ai_chat():
    """Send a message to Ollama AI and get a kid-friendly response"""
    global conversation_history
    
    data = request.json
    message = data.get('message', '').strip()
    current_emotion = data.get('emotion', 'neutral')
    child_name = data.get('childName', 'friend')
    
    if not message:
        return jsonify({"error": "No message provided"}), 400
    
    # Build the context with emotion awareness
    emotion_context = ""
    if current_emotion and current_emotion != 'neutral':
        emotion_map = {
            'happy': 'The child seems happy right now, match their energy!',
            'sad': 'The child seems a bit sad. Be extra gentle and comforting.',
            'angry': 'The child might be frustrated. Be calm and understanding.',
            'fear': 'The child seems worried. Be reassuring and supportive.',
            'surprise': 'The child seems surprised or curious!',
            'disgust': 'The child might not like something. Be understanding.'
        }
        emotion_context = emotion_map.get(current_emotion, '')
    
    # Build full prompt
    full_prompt = f"""{ROBO_SYSTEM_PROMPT}

Current context:
- Child's name: {child_name}
{f'- Emotional state: {emotion_context}' if emotion_context else ''}

Recent conversation:
{chr(10).join(conversation_history[-MAX_HISTORY:]) if conversation_history else '(New conversation)'}

Child says: "{message}"

Robo responds:"""
    
    try:
        # Call Ollama API
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "prompt": full_prompt,
                "stream": False,
                "options": {
                    "temperature": 0.7,
                    "num_predict": 150  # Keep responses short
                }
            },
            timeout=60  # First request can take longer while model loads
        )
        
        if response.status_code == 200:
            result = response.json()
            ai_response = result.get('response', '').strip()
            
            # Store in history
            conversation_history.append(f"Child: {message}")
            conversation_history.append(f"Robo: {ai_response}")
            
            # Keep history manageable
            if len(conversation_history) > MAX_HISTORY * 2:
                conversation_history = conversation_history[-MAX_HISTORY * 2:]
            
            return jsonify({
                "success": True,
                "response": ai_response,
                "model": OLLAMA_MODEL
            })
        else:
            return jsonify({
                "success": False,
                "error": f"Ollama error: {response.status_code}",
                "fallback": True
            }), 500
            
    except requests.exceptions.ConnectionError:
        return jsonify({
            "success": False,
            "error": "Ollama not running. Start Ollama on your PC!",
            "fallback": True
        }), 503
    except requests.exceptions.Timeout:
        return jsonify({
            "success": False,
            "error": "AI took too long to respond",
            "fallback": True
        }), 504
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e),
            "fallback": True
        }), 500

@app.route('/api/ai/status', methods=['GET'])
def ai_status():
    """Check if Ollama is running and available"""
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        if response.status_code == 200:
            models = response.json().get('models', [])
            model_names = [m.get('name', '') for m in models]
            has_model = any(OLLAMA_MODEL in name for name in model_names)
            return jsonify({
                "available": True,
                "models": model_names,
                "recommended_model": OLLAMA_MODEL,
                "has_recommended": has_model
            })
        return jsonify({"available": False, "error": "Ollama not responding"})
    except:
        return jsonify({"available": False, "error": "Ollama not running"})

@app.route('/api/ai/clear-history', methods=['POST'])
def clear_ai_history():
    """Clear conversation history"""
    global conversation_history
    conversation_history = []
    return jsonify({"success": True, "message": "Conversation history cleared"})

@socketio.on('connect')
def handle_connect():
    global emotion_thread_running
    print("Client connected!")
    
    # Start workers if not running
    if not emotion_thread_running:
        emotion_thread_running = True
        
        # Start frame capture thread
        capture_thread = threading.Thread(target=frame_capture_worker, daemon=True)
        capture_thread.start()
        
        # Start emotion analysis thread
        emotion_thread = threading.Thread(target=emotion_worker, daemon=True)
        emotion_thread.start()
    
    # Send initial state
    if last_response:
        socketio.emit('emotion_update', last_response)

@socketio.on('device_frame')
def handle_device_frame(data):
    """Analyze a frame sent from device camera (e.g. phone) and emit emotion to that client only."""
    global last_emotion
    image_b64 = data.get('image')
    if not image_b64:
        return
    try:
        # Decode base64 to numpy (JPEG)
        buf = base64.b64decode(image_b64)
        np_arr = np.frombuffer(buf, dtype=np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None:
            return
        det = get_detector()
        manager = get_child_manager()
        result = det.analyze_frame(frame)
        current_emotion = result.get("emotion", "neutral")
        face_detected = result.get("face_detected", False)
        recognized_child = None
        if face_detected:
            child, confidence = manager.recognize_face(frame)
            if child and confidence > 0.5:
                recognized_child = child
                manager.log_attendance(child['id'], current_emotion)
        response = det.get_emotion_response(current_emotion)
        if recognized_child:
            response["message"] = f"Hello {recognized_child.get('name', 'friend')}! {response['message']}"
        emotion_data = {
            "emotion": current_emotion,
            "age": result.get("age", "--"),
            "gender": result.get("gender", "--"),
            "face_detected": face_detected,
            "message": response["message"],
            "animation": response["animation"],
            "should_speak": current_emotion != last_emotion and face_detected,
            "recognized_child": recognized_child
        }
        last_emotion = current_emotion
        socketio.emit('emotion_update', emotion_data, room=request.sid)
    except Exception as e:
        print(f"Device frame analysis error: {e}")
        socketio.emit('emotion_update', {
            "emotion": "neutral",
            "face_detected": False,
            "message": "Could not analyze frame.",
            "animation": "idle",
            "should_speak": False,
            "recognized_child": None
        }, room=request.sid)

@socketio.on('disconnect')
def handle_disconnect():
    print("Client disconnected")

def cleanup():
    global camera, emotion_thread_running
    emotion_thread_running = False
    if camera:
        camera.release()

if __name__ == '__main__':
    try:
        print("=" * 50)
        print("Emotion Dashboard Backend")
        print("=" * 50)
        print("Video Feed: http://localhost:5001/video_feed")
        print("WebSocket: ws://localhost:5001")
        print("=" * 50)
        
        # Pre-initialize camera and detector
        print("Initializing camera...")
        get_camera()
        get_detector()
        
        # Start background workers immediately
        emotion_thread_running = True
        capture_thread = threading.Thread(target=frame_capture_worker, daemon=True)
        capture_thread.start()
        print("Camera capture started!")
        
        emotion_thread = threading.Thread(target=emotion_worker, daemon=True)
        emotion_thread.start()
        print("Emotion worker started!")
        
        # Use port 5001 instead of 5000 to avoid conflicts with macOS AirPlay Receiver
        socketio.run(app, host='0.0.0.0', port=5001, debug=False, allow_unsafe_werkzeug=True)
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        cleanup()
