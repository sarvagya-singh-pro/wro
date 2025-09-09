from flask import Response,Flask
import cv2
import threading
import queue
import time
app = Flask(__name__)
video_capture = None
video_frame_queue = queue.Queue(maxsize=2)
streaming_active = False

def create_video_capture_for_streaming():
    """Create video capture for streaming endpoint"""
    capture_configs = [
        ("udp://192.168.153.192:5000?timeout=100000&listen=1", cv2.CAP_FFMPEG),
        ("udp://0.0.0.0:5000?timeout=100000&listen=1", cv2.CAP_FFMPEG),
        ("udp://192.168.153.192:5000", cv2.CAP_FFMPEG),
        ("udp://0.0.0.0:5000", cv2.CAP_FFMPEG),
    ]
    
    for url, backend in capture_configs:
        cap = cv2.VideoCapture(url, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FPS, 25)
            
            ret, test_frame = cap.read()
            if ret and test_frame is not None:
                return cap
            else:
                cap.release()
    return None

def video_capture_worker():
    """Background worker to capture video frames"""
    global video_capture, streaming_active
    
    while streaming_active:
        if video_capture is None:
            video_capture = create_video_capture_for_streaming()
            if video_capture is None:
                time.sleep(1)
                continue
        
        ret, frame = video_capture.read()
        if ret and frame is not None:
            cv2.putText(frame, f"Live Feed - {time.strftime('%H:%M:%S')}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, "API Streaming Active", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            
            if not video_frame_queue.full():
                video_frame_queue.put(frame)
            else:
                try:
                    video_frame_queue.get_nowait() 
                    video_frame_queue.put(frame)
                except queue.Empty:
                    pass
        else:
            time.sleep(0.1)
    
    if video_capture:
        video_capture.release()

def generate_video_stream():
    """Generator function for video streaming"""
    while streaming_active:
        try:
            frame = video_frame_queue.get(timeout=1.0)
            ret, buffer = cv2.imencode('.jpg', frame, [
                cv2.IMWRITE_JPEG_QUALITY, 85,
                cv2.IMWRITE_JPEG_OPTIMIZE, 1
            ])
            
            if ret:
                frame_bytes = buffer.tobytes()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n\r\n')
            
        except queue.Empty:
            placeholder = create_placeholder_frame()
            ret, buffer = cv2.imencode('.jpg', placeholder)
            if ret:
                frame_bytes = buffer.tobytes()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n\r\n')

def create_placeholder_frame():
    """Create a placeholder frame when video is unavailable"""
    import numpy as np
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(frame, "Video Stream Unavailable", 
                (150, 220), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(frame, "Check UDP stream connection", 
                (160, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    return frame


@app.route('/api/video-stream')
def video_stream():
    """Main video streaming endpoint"""
    global streaming_active
    
    if not streaming_active:
        start_video_streaming()
    
    return Response(
        generate_video_stream(),
        mimetype='multipart/x-mixed-replace; boundary=frame',
        headers={
            'Cache-Control': 'no-cache, no-store, must-revalidate',
            'Pragma': 'no-cache',
            'Expires': '0'
        }
    )

@app.route('/api/video-stream/start', methods=['POST'])
def start_video_streaming():
    """Start video streaming service"""
    global streaming_active
    
    if not streaming_active:
        streaming_active = True
        worker_thread = threading.Thread(target=video_capture_worker, daemon=True)
        worker_thread.start()
        return jsonify({
            "status": "success",
            "message": "Video streaming started",
            "endpoint": "/api/video-stream"
        })
    else:
        return jsonify({
            "status": "info",
            "message": "Video streaming already active",
            "endpoint": "/api/video-stream"
        })

@app.route('/api/video-stream/stop', methods=['POST'])
def stop_video_streaming():
    """Stop video streaming service"""
    global streaming_active, video_capture
    
    streaming_active = False
    if video_capture:
        video_capture.release()
        video_capture = None
    
    while not video_frame_queue.empty():
        try:
            video_frame_queue.get_nowait()
        except queue.Empty:
            break
    
    return jsonify({
        "status": "success",
        "message": "Video streaming stopped"
    })

@app.route('/api/video-stream/status')
def video_stream_status():
    """Get video streaming status"""
    return jsonify({
        "streaming_active": streaming_active,
        "queue_size": video_frame_queue.qsize(),
        "endpoint": "/api/video-stream" if streaming_active else None,
        "connection_status": "connected" if video_capture and video_capture.isOpened() else "disconnected"
    })

@app.route('/video-viewer')
def video_viewer():
    """Simple HTML page to view the video stream"""
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Live Video Stream</title>
        <style>
            body { 
                font-family: Arial, sans-serif; 
                text-align: center; 
                background-color: #f0f0f0;
                margin: 0;
                padding: 20px;
            }
            .container {
                max-width: 800px;
                margin: 0 auto;
                background: white;
                padding: 20px;
                border-radius: 10px;
                box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            }
            img { 
                max-width: 100%; 
                border: 2px solid #333;
                border-radius: 5px;
            }
            .controls {
                margin: 20px 0;
            }
            button {
                padding: 10px 20px;
                margin: 0 10px;
                background-color: #4CAF50;
                color: white;
                border: none;
                border-radius: 5px;
                cursor: pointer;
                font-size: 16px;
            }
            button:hover {
                background-color: #45a049;
            }
            button.stop {
                background-color: #f44336;
            }
            button.stop:hover {
                background-color: #da190b;
            }
            .status {
                margin: 10px 0;
                padding: 10px;
                border-radius: 5px;
                font-weight: bold;
            }
            .status.active {
                background-color: #d4edda;
                color: #155724;
            }
            .status.inactive {
                background-color: #f8d7da;
                color: #721c24;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🎥 Live Video Stream</h1>
            <div id="status" class="status inactive">Stream Status: Inactive</div>
            
            <div class="controls">
                <button onclick="startStream()">▶️ Start Stream</button>
                <button class="stop" onclick="stopStream()">⏹️ Stop Stream</button>
                <button onclick="refreshStatus()">🔄 Refresh Status</button>
            </div>
            
            <img id="videoStream" src="/api/video-stream" alt="Video Stream Loading..." />
            
            <div style="margin-top: 20px;">
                <h3>API Endpoints:</h3>
                <ul style="text-align: left;">
                    <li><strong>Stream:</strong> <code>/api/video-stream</code></li>
                    <li><strong>Start:</strong> <code>POST /api/video-stream/start</code></li>
                    <li><strong>Stop:</strong> <code>POST /api/video-stream/stop</code></li>
                    <li><strong>Status:</strong> <code>GET /api/video-stream/status</code></li>
                </ul>
            </div>
        </div>

        <script>
            function startStream() {
                fetch('/api/video-stream/start', {method: 'POST'})
                    .then(response => response.json())
                    .then(data => {
                        console.log('Stream started:', data);
                        updateStatus();
                        // Refresh the image source
                        const img = document.getElementById('videoStream');
                        img.src = img.src + '?t=' + new Date().getTime();
                    })
                    .catch(error => console.error('Error:', error));
            }

            function stopStream() {
                fetch('/api/video-stream/stop', {method: 'POST'})
                    .then(response => response.json())
                    .then(data => {
                        console.log('Stream stopped:', data);
                        updateStatus();
                    })
                    .catch(error => console.error('Error:', error));
            }

            function updateStatus() {
                fetch('/api/video-stream/status')
                    .then(response => response.json())
                    .then(data => {
                        const statusDiv = document.getElementById('status');
                        if (data.streaming_active) {
                            statusDiv.textContent = `Stream Status: Active (Queue: ${data.queue_size})`;
                            statusDiv.className = 'status active';
                        } else {
                            statusDiv.textContent = 'Stream Status: Inactive';
                            statusDiv.className = 'status inactive';
                        }
                    })
                    .catch(error => console.error('Error:', error));
            }

            function refreshStatus() {
                updateStatus();
                const img = document.getElementById('videoStream');
                img.src = img.src.split('?')[0] + '?t=' + new Date().getTime();
            }

            // Update status every 5 seconds
            setInterval(updateStatus, 5000);
            
            // Initial status check
            updateStatus();
        </script>
    </body>
    </html>
    """
    return html_content
