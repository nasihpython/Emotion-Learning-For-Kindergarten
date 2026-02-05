"""
Emotion Detector Module
Wraps DeepFace for emotion, age, and gender detection
"""
import cv2
import sys
import threading

# Fix Windows console encoding
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except:
        pass

from deepface import DeepFace

class EmotionDetector:
    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.last_result = {
            "emotion": "neutral",
            "age": "--",
            "gender": "--",
            "face_detected": False
        }
        self._lock = threading.Lock()
        
    def analyze_frame(self, frame):
        """
        Analyze a frame for emotion, age, and gender.
        Returns dict with emotion, age, gender, and face_detected flag.
        """
        try:
            # First check if there's a face using fast cascade
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
            
            if len(faces) == 0:
                return {
                    "emotion": "neutral",
                    "age": "--",
                    "gender": "--",
                    "face_detected": False
                }
            
            # Run DeepFace analysis
            results = DeepFace.analyze(
                frame, 
                actions=['emotion', 'age', 'gender'],
                enforce_detection=False,
                silent=True
            )
            
            if results and len(results) > 0:
                data = results[0]
                with self._lock:
                    self.last_result = {
                        "emotion": data.get('dominant_emotion', 'neutral'),
                        "age": str(data.get('age', '--')),
                        "gender": data.get('dominant_gender', '--'),
                        "face_detected": True
                    }
                return self.last_result
                
        except Exception as e:
            print(f"Emotion detection error: {e}")
        
        return self.last_result
    
    def get_emotion_response(self, emotion):
        """
        Get a kid-friendly response based on detected emotion.
        """
        responses = {
            "happy": {
                "message": "Wow! You look so happy! Keep smiling, you're doing amazing!",
                "animation": "dance"
            },
            "sad": {
                "message": "Hey buddy, it's okay to feel sad sometimes. Take a deep breath. I'm here for you!",
                "animation": "comfort"
            },
            "angry": {
                "message": "I can see you're frustrated. Let's take a break and count to 10 together!",
                "animation": "calm"
            },
            "fear": {
                "message": "Don't worry, you're safe here! Remember, making mistakes is how we learn!",
                "animation": "encourage"
            },
            "surprise": {
                "message": "Whoa! Something surprised you! That's exciting!",
                "animation": "excited"
            },
            "disgust": {
                "message": "Hmm, something bothering you? Let's figure it out together!",
                "animation": "think"
            },
            "neutral": {
                "message": "Looking focused! You're doing great, keep it up!",
                "animation": "idle"
            }
        }
        
        return responses.get(emotion.lower(), responses["neutral"])
