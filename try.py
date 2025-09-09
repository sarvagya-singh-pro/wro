from flask import Flask, Response, jsonify, request
from flask_cors import CORS
import cv2
import threading
import queue
from ultralytics import YOLO
import time
import base64
import json
import os
import platform
import numpy as np
import time
# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Load your trained model
model = YOLO("best.pt")

# Configuration for crack detection
CRACK_CONFIDENCE_THRESHOLD = 0.85

# Global variables
feed_stopped = False
detection_stopped = False
last_detection = None
last_detection_frame = None  # Store the actual detection frame
detection_stats = {
    "total_detections": 0,
    "detection_active": True,
    "last_detection_time": None
}

# Video capture global variable
cap = None
frame_lock = threading.Lock()
current_frame = None
import requests
from io import BytesIO
result=None
def send_frame_to_api(image_b64):
    global result
    """Send detected frame to external API."""
    try:
        # Decode base64 to bytes
        image_bytes = base64.b64decode(image_b64)
        files = {
            'file': ('detected_crack.jpg', BytesIO(image_bytes), 'image/jpeg')
        }
        response = requests.post("http://localhost:8000/analyze-crack", files=files)

        if response.status_code == 200:
            print("✅ Successfully sent detected frame to API!")
            print("🔍 API Response:", response.json())
            result = response.json()
        else:
            print(f"❌ Failed to send image. Status: {response.status_code}")
            print(response.text)
    except Exception as e:
        print(f"❌ Error sending frame to API: {e}")
def create_pi_camera_capture():
    """Create video capture specifically for Pi camera UDP stream"""
    
    # Your Pi camera stream configuration
    pi_stream_url = "udp://192.168.221.83:5002?timeout=5000000&listen=1"
    
    print(f"🎥 Connecting to Pi Camera stream: {pi_stream_url}")
    
    # Try different capture configurations for Pi camera
    capture_configs = [
        # Primary configuration for your Pi stream
        (pi_stream_url, cv2.CAP_FFMPEG),
        # Fallback configurations
        ("udp://127.0.1.1:5002?timeout=5000000&listen=1", cv2.CAP_FFMPEG),
        ("udp://0.0.0.0:5002?timeout=5000000&listen=1", cv2.CAP_FFMPEG),
    ]
    
    for url, backend in capture_configs:
        print(f"🔍 Trying Pi camera connection: {url}")
        
        try:
            capture = cv2.VideoCapture(url, backend)
            
            if capture.isOpened():
                # Optimized settings for Pi camera low-latency stream
                capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimal buffer for low latency
                capture.set(cv2.CAP_PROP_FPS, 15)        # Match Pi camera 15 FPS
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, 160)   # Match Pi camera resolution
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 120)  # Match Pi camera resolution
                
                # Test frame reading with timeout
                print("📡 Testing Pi camera frame reception...")
                for attempt in range(10):  # Try multiple frames
                    ret, test_frame = capture.read()
                    if ret and test_frame is not None:
                        h, w = test_frame.shape[:2]
                        print(f"✅ Pi Camera Connected Successfully!")
                        print(f"   📐 Resolution: {w}x{h}")
                        print(f"   🎯 Stream URL: {url}")
                        print(f"   📊 Frame format: {test_frame.dtype}")
                        return capture
                    time.sleep(0.1)  # Small delay between attempts
                
                print(f"❌ Pi camera connected but no frames received from: {url}")
                capture.release()
            else:
                print(f"❌ Failed to open Pi camera stream: {url}")
                
        except Exception as e:
            print(f"❌ Error connecting to Pi camera {url}: {e}")
    
    print("❌ Could not connect to Pi camera stream")
    print("🔧 Troubleshooting tips:")
    print("   1. Ensure Pi camera FFmpeg command is running")
    print("   2. Check network connectivity to 192.168.153.192")
    print("   3. Verify UDP port 5000 is not blocked")
    print("   4. Try running: netstat -an | grep 5000")
    
    return None

def play_alert_sound():
    """Play alert sound when crack is detected"""
    try:
        system = platform.system().lower()
        
        if system == "windows":
            try:
                import winsound
                winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
                for _ in range(3):
                    winsound.Beep(1000, 200)
                    time.sleep(0.1)
                print("🔊 Windows alert sound played")
            except ImportError:
                os.system("echo \a")
                
        elif system == "darwin":  # macOS
            try:
                os.system("afplay /System/Library/Sounds/Sosumi.aiff")
                print("🔊 macOS alert sound played")
            except:
                os.system("osascript -e 'beep 3'")
                
        elif system == "linux":
            try:
                result = os.system("paplay /usr/share/sounds/alsa/Front_Left.wav 2>/dev/null")
                if result != 0:
                    result = os.system("aplay /usr/share/sounds/alsa/Front_Left.wav 2>/dev/null")
                    if result != 0:
                        os.system("speaker-test -t sine -f 1000 -l 1 -s 1 2>/dev/null &")
                        time.sleep(0.2)
                        os.system("pkill speaker-test 2>/dev/null")
                print("🔊 Linux alert sound played")
            except:
                for _ in range(3):
                    os.system("echo -e '\a'")
                    time.sleep(0.2)
        else:
            for _ in range(3):
                os.system("echo -e '\a'")
                time.sleep(0.2)
            print("🔊 Generic beep sound played")
            
    except Exception as e:
        print(f"🔇 Could not play sound: {e}")
        print("🔊 *BEEP* *BEEP* *BEEP* (Sound Alert)")

def save_crack_image_locally(frame, confidence, class_name):
    """Save crack image locally as backup"""
    try:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"pi_camera_crack_{timestamp}_conf{confidence:.2f}.jpg"
        cv2.imwrite(filename, frame)
        print(f"💾 Saved Pi camera crack image: {filename}")
        return filename
    except Exception as e:
        print(f"❌ Error saving Pi camera image: {e}")
        return None

def draw_detection_on_frame(frame, bbox_original, confidence, class_name):
    """Draw bounding box and detection info on frame"""
    # Create a copy of the frame to draw on
    detection_frame = frame.copy()
    
    # Draw bounding box
    x1, y1, x2, y2 = map(int, bbox_original)
    cv2.rectangle(detection_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
    
    # Add detection label
    label = f"{class_name}: {confidence:.2f}"
    label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
    
    # Draw label background
    cv2.rectangle(detection_frame, (x1, y1 - label_size[1] - 10), 
                 (x1 + label_size[0], y1), (0, 0, 255), -1)
    
    # Draw label text
    cv2.putText(detection_frame, label, (x1, y1 - 5), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    
    return detection_frame

def pi_camera_capture_thread():
    """Background thread to continuously capture Pi camera frames"""
    global cap, current_frame, detection_stopped, last_detection, detection_stats, feed_stopped, last_detection_frame
    
    inference_queue = queue.Queue(maxsize=1)
    frame_count = 0
    reconnect_attempts = 0
    max_reconnect_attempts = 10
    
    def inference_worker():
        """Worker thread for processing frames and detecting cracks"""
        global detection_stopped, last_detection, detection_stats, feed_stopped, last_detection_frame
        
        while True:
            try:
                frame = inference_queue.get(timeout=0.1)
                if frame is None:
                    break
                    
                if detection_stopped:
                    time.sleep(0.1)
                    continue
                
                # Resize frame for better YOLO performance (Pi camera is 160x120, quite small)
                # Upscale to at least 320x240 for better detection
                resized_frame = cv2.resize(frame, (320, 240), interpolation=cv2.INTER_CUBIC)
                
                # Run inference on resized frame
                results = model(resized_frame, verbose=False, imgsz=320, conf=0.4, device='cpu')
                
                # Check for crack detections
                if results and len(results) > 0 and not detection_stopped:
                    for detection in results[0].boxes:
                        if detection is not None:
                            confidence = float(detection.conf)
                            class_id = int(detection.cls)
                            class_name = model.names[class_id].lower()
                            bbox = detection.xyxy[0].cpu().numpy()
                            
                            # Scale bbox back to original frame size
                            scale_x = frame.shape[1] / 320
                            scale_y = frame.shape[0] / 240
                            bbox_original = [
                                bbox[0] * scale_x, bbox[1] * scale_y,
                                bbox[2] * scale_x, bbox[3] * scale_y
                            ]
                            
                            if 'crack' in class_name and confidence >= CRACK_CONFIDENCE_THRESHOLD:
                                print(f"\n🚨 PI CAMERA CRACK DETECTED! 🚨")
                                print(f"   📱 Source: Pi Camera (160x120 → 320x240)")
                                print(f"   🎯 Confidence: {confidence:.3f} ({confidence*100:.1f}%)")
                                print(f"   🏷️  Class: {class_name}")
                                print(f"   📐 BBox (original): {bbox_original}")
                                
                                # Play alert sound
                                sound_thread = threading.Thread(target=play_alert_sound, daemon=True)
                                sound_thread.start()
                                
                                # Create detection frame with bounding box drawn
                                detection_frame_with_bbox = draw_detection_on_frame(frame, bbox_original, confidence, class_name)
                                
                                # Upscale detection frame for better viewing
                                upscaled_detection_frame = cv2.resize(detection_frame_with_bbox, (640, 480), interpolation=cv2.INTER_CUBIC)
                                
                                # Store the detection frame for static display
                                last_detection_frame = upscaled_detection_frame.copy()
                                
                                # Save original Pi camera frame (not resized)
                                local_file = save_crack_image_locally(detection_frame_with_bbox, confidence, class_name)
                                
                                # Update detection data using original frame
                                _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                                image_base64 = base64.b64encode(buffer).decode('utf-8')
                                
                                last_detection = {
                                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                                    "confidence": float(confidence),
                                    "class_name": str(class_name),
                                    "bbox": {
                                        "x1": float(bbox_original[0]),
                                        "y1": float(bbox_original[1]), 
                                        "x2": float(bbox_original[2]),
                                        "y2": float(bbox_original[3])
                                    },
                                    "image": image_base64,
                                    "local_file": local_file,
                                    "source": "pi_camera",
                                    "original_resolution": f"{frame.shape[1]}x{frame.shape[0]}",
                                    "detection_resolution": "320x240"
                                }
                                
                                
                                detection_stats["total_detections"] += 1
                                detection_stats["last_detection_time"] = time.time()
                                
                                # Stop detection AND live feed
                                detection_stopped = True
                                feed_stopped = True
                                detection_stats["detection_active"] = False
                                print("\n🛑 STOPPING PI CAMERA CRACK DETECTION AND LIVE FEED")
                                print("   📱 Pi Camera detection and feed stopped")
                                print("   🖼️ Last detection frame preserved for further processing")
                                time.sleep(1)
                                send_frame_to_api(image_base64)
                                break
                                
            except queue.Empty:
                continue
            except Exception as e:
                print(f"❌ Pi camera inference error: {e}")
    
    # Start inference thread
    inference_thread = threading.Thread(target=inference_worker, daemon=True)
    inference_thread.start()
    
    while True:
        try:
            if cap is None:
                print("🔄 Attempting to connect to Pi camera...")
                cap = create_pi_camera_capture()
                if cap is None:
                    reconnect_attempts += 1
                    if reconnect_attempts >= max_reconnect_attempts:
                        print(f"❌ Failed to connect to Pi camera after {max_reconnect_attempts} attempts")
                        print("   📱 Please check Pi camera FFmpeg stream is running")
                        break
                    time.sleep(5)
                    continue
                else:
                    reconnect_attempts = 0
                    print("✅ Pi camera connection established")
                
            ret, frame = cap.read()
            if ret and frame is not None:
                with frame_lock:
                    current_frame = frame.copy()
                
                frame_count += 1
                
                # Submit frame for processing (every 2nd frame to match Pi camera 15 FPS)
                if not detection_stopped and frame_count % 2 == 0:
                    if inference_queue.empty():
                        inference_queue.put(frame.copy())
                        
                # Log Pi camera stats every 100 frames
                if frame_count % 100 == 0:
                    h, w = frame.shape[:2]
                    print(f"📱 Pi Camera Stats: Frame {frame_count}, Resolution: {w}x{h}")
                        
            else:
                print("❌ Failed to read Pi camera frame, attempting reconnect...")
                if cap:
                    cap.release()
                cap = None
                time.sleep(2)
                
        except Exception as e:
            print(f"❌ Pi camera capture error: {e}")
            if cap:
                cap.release()
            cap = None
            time.sleep(2)

def generate_pi_camera_frames():
    """Generate Pi camera frames for streaming"""
    global current_frame, detection_stopped, feed_stopped, last_detection_frame
    
    while True:
        # Check if feed should be stopped due to crack detection
        if feed_stopped and last_detection_frame is not None:
            # Show the static detection frame with bounding box
            frame = last_detection_frame.copy()
            
            # Add status overlay on the detection frame
            cv2.putText(frame, "CRACK DETECTED - FEED STOPPED", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(frame, f"Total Detections: {detection_stats['total_detections']}", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, "Use 'Reset Detection' to continue", 
                       (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                           
        elif feed_stopped:
            # Fallback if no detection frame is available
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(frame, "CRACK DETECTED - NO FRAME AVAILABLE", (100, 240), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                           
        else:
            with frame_lock:
                if current_frame is not None:
                    frame = current_frame.copy()
                else:
                    # Create a "No Pi Camera Signal" frame
                    frame = np.zeros((240, 320, 3), dtype=np.uint8)
                    cv2.putText(frame, "No Pi Camera Signal", (50, 120), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    cv2.putText(frame, "Check FFmpeg Stream", (60, 150), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Upscale Pi camera frame for better web viewing (160x120 is very small)
            if frame.shape[0] < 300:  # If it's the small Pi camera frame
                frame = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_CUBIC)
            
            # Add status overlay
            status_color = (0, 255, 0) if not detection_stopped else (0, 0, 255)
            status_text = "PI CAMERA: ACTIVE" if not detection_stopped else "PI CAMERA: STOPPED"
            
            cv2.putText(frame, status_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
            cv2.putText(frame, f"Detections: {detection_stats['total_detections']}", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(frame, "Source: Pi Camera UDP Stream", 
                       (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        
        # Encode frame
        try:
            ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ret:
                frame_bytes = buffer.tobytes()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        except Exception as e:
            print(f"❌ Pi camera frame encoding error: {e}")
            
        time.sleep(0.067)  # ~15 FPS to match Pi camera

# Flask Routes

@app.route('/')
def index():
     global result
     return jsonify(result), 200

@app.route('/video_feed')
def video_feed():
    """Pi camera video streaming route"""
    return Response(generate_pi_camera_frames(), 
                   mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/reset-detection', methods=['POST'])
def reset_detection():
    """Reset the Pi camera detection system and restart live feed"""
    global detection_stopped, last_detection, detection_stats, feed_stopped, last_detection_frame
    
    detection_stopped = False
    feed_stopped = False
    last_detection_frame = None  # Clear the static detection frame
    detection_stats["detection_active"] = True
    print("🔄 Pi camera detection system and live feed reset")
    
    return jsonify({
        "message": "Pi camera detection system and live feed reset",
        "detection_active": True,
        "feed_active": True,
        "source": "pi_camera"
    })

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    global feed_stopped
    return jsonify({
        "status": "healthy",
        "model_loaded": True,
        "pi_camera_connected": cap is not None and cap.isOpened(),
        "detection_active": not detection_stopped,
        "feed_active": not feed_stopped,
        "source": "pi_camera_udp_stream"
    })

@app.route('/api/status', methods=['GET'])
def get_status():
    """Get Pi camera detection system status"""
    global feed_stopped
    return jsonify({
        "detection_active": not detection_stopped,
        "feed_active": not feed_stopped,
        "total_detections": detection_stats["total_detections"],
        "last_detection_time": detection_stats["last_detection_time"],
        "crack_threshold": CRACK_CONFIDENCE_THRESHOLD,
        "pi_camera_connected": cap is not None and cap.isOpened(),
        "source": "pi_camera_udp_stream",
        "stream_url": "udp://192.168.153.192:5000"
    })

@app.route('/api/latest-detection', methods=['GET'])
def get_latest_detection():
    """Get the latest Pi camera crack detection"""
    if last_detection:
        return jsonify(last_detection)
    else:
        return jsonify({"message": "No Pi camera detections yet"}), 404

@app.route('/api/clear-all-detections', methods=['POST'])
def clear_all_detections():
    """Clear all detection data including images and reset count"""
    global detection_stats, last_detection, last_detection_frame
    
    try:
        # Reset all detection data
        detection_stats["total_detections"] = 0
        detection_stats["last_detection_time"] = None
        last_detection = None
        last_detection_frame = None  # Clear the static detection frame
        
        print("🗑️ All detection data cleared")
        
        return jsonify({
            "message": "All detection data cleared",
            "total_detections": 0,
            "last_detection": None,
            "status": "success"
        })
        
    except Exception as e:
        print(f"❌ Error clearing detections: {e}")
        return jsonify({
            "error": str(e),
            "status": "failed"
        }), 500

def initialize_pi_camera_system():
    """Initialize the Pi camera system"""
    global cap
    
    print("\n" + "="*60)
    print("📱 PI CAMERA FLASK STREAMING SERVER STARTING")
    print("="*60)
    
    print("\n🎥 Pi Camera Configuration:")
    print("   • Stream URL: udp://192.168.153.192:5000")
    print("   • Resolution: 160x120 (upscaled for detection)")
    print("   • Frame Rate: 15 FPS")
    print("   • Format: MPEG-TS over UDP")
    print("   • Static Frame: Shows last detection frame when crack detected")
    
    # Initialize Pi camera capture
    cap = create_pi_camera_capture()
    if cap is None:
        print("⚠️  Could not connect to Pi camera stream")
        print("   Server will still run, but will show 'No Signal'")
        print("   Make sure FFmpeg command is running on Pi")
    
    # Start Pi camera capture thread
    pi_camera_thread = threading.Thread(target=pi_camera_capture_thread, daemon=True)
    pi_camera_thread.start()
    
    print("\n🎯 SYSTEM CONFIGURATION:")
    print(f"   • Crack detection threshold: {CRACK_CONFIDENCE_THRESHOLD*100}% confidence")
    print(f"   • Pi camera capture: {'✅ Connected' if cap else '❌ No Signal'}")
    print(f"   • Model loaded: ✅ YOLO model ready")
    print(f"   • Frame processing: 160x120 → 320x240 for detection")
    print(f"   • Static detection frame: ✅ Enabled for further processing")
    
    print("\n📡 AVAILABLE ENDPOINTS:")
    print("   • http://localhost:5001/ - Pi camera web interface")
    print("   • http://localhost:5001/video_feed - Pi camera stream (static frame on detection)")
    print("   • http://localhost:5001/api/status - Detection & feed status")
    print("   • http://localhost:5001/api/latest-detection - Latest crack detection")
    print("   • http://localhost:5001/api/reset-detection - Reset detection & restart feed")
    print("   • http://localhost:5001/api/health - Health check")
    
    print("\n📋 USAGE:")
    print("   1. Ensure Pi camera FFmpeg stream is running")
    print("   2. Open http://localhost:5001 in your browser")
    print("   3. Live feed will show Pi camera stream")
    print("   4. When crack detected: shows static detection frame with bounding box")
    print("   5. Use 'Reset Detection' button to restart live feed")
    print("   6. Static detection frame preserved for further processing")
    print("="*60)

if __name__ == '__main__':
    try:
        initialize_pi_camera_system()
        app.run(host='0.0.0.0', port=5001, debug=False, threaded=True)
    except KeyboardInterrupt:
        print("\n🛑 Pi camera server stopped by user")
    finally:
        if cap:
            cap.release()
        print("🎯 PI CAMERA FLASK SERVER SHUTDOWN COMPLETE")