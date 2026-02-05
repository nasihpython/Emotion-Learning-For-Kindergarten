"""
Child Manager Module
Handles child registration, storage, and face recognition
"""
import os
import json
import cv2
import csv
import numpy as np
import base64
from datetime import datetime
import sys
import shutil

# Fix Windows console encoding
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except:
        pass

class ChildManager:
    def __init__(self, data_dir="data"):
        self.data_dir = data_dir
        self.children_file = os.path.join(data_dir, "children.json")
        self.photos_dir = os.path.join(data_dir, "photos")
        self.attendance_file = os.path.join(data_dir, "attendance.json")
        self.attendance_csv = os.path.join(data_dir, "attendance_log.csv")
        
        # Path to old student database (one level up from backend folder)
        # Project layout:
        #   emotion-dashboard/
        #     backend/        <-- this file
        #     student_db/     <-- legacy photos live here
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.old_student_db = os.path.join(project_root, "student_db")
        self.old_attendance_log = os.path.join(project_root, "attendance_log.csv")
        
        # Create directories if they don't exist
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.photos_dir, exist_ok=True)
        
        # Load existing data (and normalize any old Windows-style paths)
        self.children = self._load_children()
        self.attendance = self._load_attendance()
        
        # Import from old database if children list is empty
        if len(self.children) == 0:
            self._import_from_old_database()
        else:
            # Check if we need to import missing students
            self._check_and_import_missing()
        
        # Face recognizer for known children
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        # Store face encodings (simple approach using face histogram)
        self.face_encodings = {}
        self._load_face_encodings()
        
        # Create CSV log if it doesn't exist
        self._create_csv_log()
        
        print(f"ChildManager initialized with {len(self.children)} children")
    
    def _check_and_import_missing(self):
        """Check for students in old DB that aren't imported yet"""
        if not os.path.exists(self.old_student_db):
            return
        
        # Get existing student IDs
        existing_ids = set()
        for child in self.children.values():
            if child.get('imported_from'):
                existing_ids.add(child['imported_from'])
        
        # Check for new files
        files = [f for f in os.listdir(self.old_student_db) 
                 if f.lower().endswith(('.jpg', '.png', '.jpeg')) and not f.startswith('.')]
        
        new_files = [f for f in files if f not in existing_ids]
        
        if new_files:
            print(f"Found {len(new_files)} new students to import")
            self._import_specific_files(new_files)
    
    def _import_specific_files(self, files):
        """Import specific files from old database"""
        imported = 0
        for file in files:
            try:
                name_part = os.path.splitext(file)[0]
                
                if "_" in name_part:
                    parts = name_part.rsplit("_", 1)
                    name = parts[0]
                    student_id = parts[1]
                else:
                    name = name_part
                    student_id = f"STU{len(self.children)+1:04d}"
                
                child_id = f"student_{student_id}"
                counter = 1
                while child_id in self.children:
                    child_id = f"student_{student_id}_{counter}"
                    counter += 1
                
                src_path = os.path.join(self.old_student_db, file)
                dst_path = os.path.join(self.photos_dir, f"{child_id}.jpg")
                
                if file.lower().endswith('.png'):
                    img = cv2.imread(src_path)
                    if img is not None:
                        cv2.imwrite(dst_path, img)
                else:
                    shutil.copy2(src_path, dst_path)
                
                self.children[child_id] = {
                    "id": child_id,
                    "student_id": student_id,
                    "name": name,
                    "age": None,
                    "parent_name": None,
                    "photo_path": dst_path,
                    "registered_at": datetime.now().isoformat(),
                    "imported_from": file,
                    "notes": ""
                }
                
                imported += 1
                print(f"  > Imported: {name} (ID: {student_id})")
                
            except Exception as e:
                print(f"  x Failed to import {file}: {e}")
        
        if imported > 0:
            self._save_children()
            print(f"[System] Imported {imported} students")
    
    def _import_from_old_database(self):
        """Import students from the old student_db folder"""
        if not os.path.exists(self.old_student_db):
            print(f"Old student database not found at: {self.old_student_db}")
            return
        
        print(f"Importing students from: {self.old_student_db}")
        
        # Get all image files
        files = [f for f in os.listdir(self.old_student_db) 
                 if f.lower().endswith(('.jpg', '.png', '.jpeg')) and not f.startswith('.')]
        
        imported = 0
        for file in files:
            try:
                # Parse filename: Name_ID.jpg
                name_part = os.path.splitext(file)[0]  # Remove extension
                
                if "_" in name_part:
                    parts = name_part.rsplit("_", 1)  # Split from right to handle names with underscores
                    name = parts[0]
                    student_id = parts[1]
                else:
                    name = name_part
                    student_id = f"STU{imported+1:04d}"
                
                # Generate child ID
                child_id = f"student_{student_id}"
                
                # Copy photo
                src_path = os.path.join(self.old_student_db, file)
                dst_path = os.path.join(self.photos_dir, f"{child_id}.jpg")
                
                # Convert to JPG if PNG
                if file.lower().endswith('.png'):
                    img = cv2.imread(src_path)
                    cv2.imwrite(dst_path, img)
                else:
                    shutil.copy2(src_path, dst_path)
                
                # Create child record
                self.children[child_id] = {
                    "id": child_id,
                    "student_id": student_id,
                    "name": name,
                    "age": None,
                    "parent_name": None,
                    "photo_path": dst_path,
                    "registered_at": datetime.now().isoformat(),
                    "imported_from": file,
                    "notes": ""
                }
                
                imported += 1
                print(f"  > Imported: {name} (ID: {student_id})")
                
            except Exception as e:
                print(f"  x Failed to import {file}: {e}")
        
        if imported > 0:
            self._save_children()
            print(f"[System] Imported {imported} students from old database")
        
        # Also import old attendance log if exists
        self._import_old_attendance()
    
    def _import_old_attendance(self):
        """Import attendance records from old CSV log"""
        if not os.path.exists(self.old_attendance_log):
            return
        
        try:
            with open(self.old_attendance_log, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    # Find matching child
                    child_id = None
                    for cid, child in self.children.items():
                        if child.get('student_id') == row.get('ID') or child.get('name') == row.get('Name'):
                            child_id = cid
                            break
                    
                    if child_id:
                        record = {
                            "child_id": child_id,
                            "child_name": row.get('Name', 'Unknown'),
                            "student_id": row.get('ID', '--'),
                            "date": row.get('Date'),
                            "check_in_time": f"{row.get('Date')}T{row.get('Time')}",
                            "status": row.get('Status', 'Present'),
                            "emotions": []
                        }
                        self.attendance.append(record)
            
            self._save_attendance()
            print(f"[System] Imported old attendance records")
        except Exception as e:
            print(f"Error importing old attendance: {e}")
    
    def _create_csv_log(self):
        """Create CSV attendance log file"""
        if not os.path.exists(self.attendance_csv):
            with open(self.attendance_csv, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(["Name", "Student_ID", "Date", "Time", "Emotion", "Status"])
    
    def _load_children(self):
        """Load children data from JSON file"""
        if os.path.exists(self.children_file):
            try:
                with open(self.children_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)

                # Normalize any Windows-style backslash paths so they work on macOS/Linux
                # (older exports may have stored paths like "data\\photos\\student_123.jpg")
                if isinstance(data, dict):
                    for child in data.values():
                        photo_path = child.get("photo_path")
                        if isinstance(photo_path, str):
                            child["photo_path"] = os.path.normpath(photo_path)

                return data
            except Exception as e:
                print(f"Error loading children: {e}")
        return {}
    
    def _save_children(self):
        """Save children data to JSON file"""
        try:
            with open(self.children_file, 'w', encoding='utf-8') as f:
                json.dump(self.children, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"Error saving children: {e}")
    
    def _load_attendance(self):
        """Load attendance records from JSON file"""
        if os.path.exists(self.attendance_file):
            try:
                with open(self.attendance_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                print(f"Error loading attendance: {e}")
        return []
    
    def _save_attendance(self):
        """Save attendance records to JSON file"""
        try:
            with open(self.attendance_file, 'w', encoding='utf-8') as f:
                json.dump(self.attendance, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"Error saving attendance: {e}")
    
    def _load_face_encodings(self):
        """Load face encodings for all registered children"""
        for child_id, child in self.children.items():
            photo_path = child.get("photo_path")
            if photo_path and os.path.exists(photo_path):
                try:
                    img = cv2.imread(photo_path)
                    if img is not None:
                        encoding = self._get_face_encoding(img)
                        if encoding is not None:
                            self.face_encodings[child_id] = encoding
                except Exception as e:
                    print(f"Error loading face encoding for {child_id}: {e}")
    
    def _get_face_encoding(self, image):
        """Get a simple face encoding (histogram-based) from an image"""
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
            
            if len(faces) == 0:
                return None
            
            # Get the largest face
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            face_roi = gray[y:y+h, x:x+w]
            
            # Resize to standard size
            face_roi = cv2.resize(face_roi, (100, 100))
            
            # Calculate histogram as encoding
            hist = cv2.calcHist([face_roi], [0], None, [64], [0, 256])
            cv2.normalize(hist, hist)
            
            return hist.flatten()
        except Exception as e:
            print(f"Error getting face encoding: {e}")
            return None
    
    def _compare_faces(self, encoding1, encoding2):
        """Compare two face encodings and return similarity score"""
        if encoding1 is None or encoding2 is None:
            return 0
        try:
            # Use histogram correlation
            score = cv2.compareHist(
                encoding1.reshape(-1, 1).astype(np.float32),
                encoding2.reshape(-1, 1).astype(np.float32),
                cv2.HISTCMP_CORREL
            )
            return score
        except:
            return 0
    
    def register_child(self, name, age=None, parent_name=None, photo_base64=None, frame=None, student_id=None):
        """Register a new child"""
        # Generate unique student ID if not provided
        if not student_id:
            student_id = f"STU{len(self.children)+1:04d}"
        
        # Generate internal child ID
        child_id = f"student_{student_id}"
        
        # Make sure child_id is unique
        counter = 1
        while child_id in self.children:
            child_id = f"student_{student_id}_{counter}"
            counter += 1
        
        photo_path = None
        
        # Save photo from base64 or frame
        if photo_base64:
            try:
                # Decode base64 image
                img_data = base64.b64decode(photo_base64.split(',')[1] if ',' in photo_base64 else photo_base64)
                photo_path = os.path.join(self.photos_dir, f"{child_id}.jpg")
                with open(photo_path, 'wb') as f:
                    f.write(img_data)
            except Exception as e:
                print(f"Error saving photo from base64: {e}")
        elif frame is not None:
            try:
                photo_path = os.path.join(self.photos_dir, f"{child_id}.jpg")
                cv2.imwrite(photo_path, frame)
            except Exception as e:
                print(f"Error saving photo from frame: {e}")
        
        # Create child record
        child = {
            "id": child_id,
            "student_id": student_id,
            "name": name,
            "age": age,
            "parent_name": parent_name,
            "photo_path": photo_path,
            "registered_at": datetime.now().isoformat(),
            "favorite_color": None,
            "notes": ""
        }
        
        self.children[child_id] = child
        self._save_children()
        
        # Store face encoding
        if photo_path and os.path.exists(photo_path):
            img = cv2.imread(photo_path)
            if img is not None:
                encoding = self._get_face_encoding(img)
                if encoding is not None:
                    self.face_encodings[child_id] = encoding
        
        print(f"Registered student: {name} (Student ID: {student_id})")
        return child
    
    def get_child(self, child_id):
        """Get a child by ID"""
        return self.children.get(child_id)
    
    def get_all_children(self):
        """Get all registered children"""
        return list(self.children.values())
    
    def update_child(self, child_id, **kwargs):
        """Update a child's information"""
        if child_id not in self.children:
            return None
        
        for key, value in kwargs.items():
            if key in self.children[child_id]:
                self.children[child_id][key] = value
        
        self._save_children()
        return self.children[child_id]
    
    def delete_child(self, child_id):
        """Delete a child"""
        if child_id not in self.children:
            return False
        
        # Delete photo
        photo_path = self.children[child_id].get("photo_path")
        if photo_path and os.path.exists(photo_path):
            try:
                os.remove(photo_path)
            except:
                pass
        
        # Remove from face encodings
        if child_id in self.face_encodings:
            del self.face_encodings[child_id]
        
        del self.children[child_id]
        self._save_children()
        
        print(f"Deleted child: {child_id}")
        return True
    
    def recognize_face(self, frame, threshold=0.5):
        """Try to recognize a face in the frame"""
        if frame is None or len(self.face_encodings) == 0:
            return None, 0
        
        encoding = self._get_face_encoding(frame)
        if encoding is None:
            return None, 0
        
        best_match = None
        best_score = 0
        
        for child_id, stored_encoding in self.face_encodings.items():
            score = self._compare_faces(encoding, stored_encoding)
            if score > best_score and score > threshold:
                best_score = score
                best_match = child_id
        
        if best_match:
            return self.children.get(best_match), best_score
        
        return None, 0
    
    def log_attendance(self, child_id, emotion="neutral"):
        """Log attendance for a child"""
        today = datetime.now().strftime("%Y-%m-%d")
        now_iso = datetime.now().isoformat()
        now_time = datetime.now().strftime("%H:%M:%S")
        
        child = self.children.get(child_id, {})
        student_id = child.get("student_id", "--")
        child_name = child.get("name", "Unknown")
        
        # Check if already logged today
        for record in self.attendance:
            if record["child_id"] == child_id and record["date"] == today:
                # Update emotion
                record["emotions"].append({
                    "emotion": emotion,
                    "time": now_iso
                })
                self._save_attendance()
                return record
        
        # Create new attendance record
        record = {
            "child_id": child_id,
            "child_name": child_name,
            "student_id": student_id,
            "date": today,
            "check_in_time": now_iso,
            "status": "Present",
            "emotions": [{
                "emotion": emotion,
                "time": now_iso
            }]
        }
        
        self.attendance.append(record)
        self._save_attendance()
        
        # Also write to CSV log
        try:
            with open(self.attendance_csv, 'a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([child_name, student_id, today, now_time, emotion, "Present"])
        except Exception as e:
            print(f"Error writing to CSV: {e}")
        
        print(f"Logged attendance for {child_name} (ID: {student_id})")
        return record
    
    def get_attendance_today(self):
        """Get today's attendance records"""
        today = datetime.now().strftime("%Y-%m-%d")
        return [r for r in self.attendance if r["date"] == today]
    
    def get_attendance_history(self, child_id=None, days=7):
        """Get attendance history"""
        from datetime import timedelta
        cutoff = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
        
        records = [r for r in self.attendance if r["date"] >= cutoff]
        
        if child_id:
            records = [r for r in records if r["child_id"] == child_id]
        
        return sorted(records, key=lambda x: x["date"], reverse=True)
    
    def get_emotion_stats(self, child_id=None, days=7):
        """Get emotion statistics"""
        records = self.get_attendance_history(child_id, days)
        
        emotion_counts = {}
        for record in records:
            for emotion_entry in record.get("emotions", []):
                emotion = emotion_entry.get("emotion", "neutral")
                emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
        
        return emotion_counts
    
    def get_child_photo_base64(self, child_id):
        """Get a child's photo as base64"""
        child = self.children.get(child_id)
        if not child:
            return None
        
        photo_path = child.get("photo_path")
        if not photo_path or not os.path.exists(photo_path):
            return None
        
        try:
            with open(photo_path, 'rb') as f:
                img_data = f.read()
            return f"data:image/jpeg;base64,{base64.b64encode(img_data).decode()}"
        except:
            return None


# Singleton instance
_child_manager = None

def get_child_manager():
    global _child_manager
    if _child_manager is None:
        _child_manager = ChildManager()
    return _child_manager
