from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename
from ollama import chat
import os
from pathlib import Path

app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'tiff'}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

Path(UPLOAD_FOLDER).mkdir(exist_ok=True)

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def analyze_crack_image(image_path: str, model: str = "llava-phi3") -> str:
    """
    Analyze crack in image using Ollama vision model
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")
    
    prompt = """
    You are an expert crack detection assistant.
    Analyze the crack in this image and provide:
    limit your context size to 20 words
    
    1. A detailed visual description (size, depth, orientation).
    2. Classification of the crack type (hairline, structural, surface, etc.).
    3. Severity assessment (minor, moderate, severe).
    4. Suggested fixing/repair approach with materials needed.
    5. Priority level for repair (low, medium, high, urgent).

    """
    
    try:
        response = chat(
            model=model,
            messages=[{
                "role": "user",
                "content": prompt,
                "images": [image_path]
            }]
        )
        
        return response['message']['content']
    
    except Exception as e:
        raise Exception(f"Failed to analyze image: {e}")

@app.route('/', methods=['GET'])
def home():
    return jsonify({"message": "Crack Analysis API is running", "version": "1.0.0"})

@app.route('/analyze-crack', methods=['POST'])
def analyze_crack_endpoint():
    try:
        # Check if file is in request
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        
        # Check if file is selected
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Check file type
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Only images are allowed'}), 400
        
        # Save file
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)
        
        # Analyze crack
        analysis_result = analyze_crack_image(file_path)
        print(analysis_result)
        # Clean up (optional)
        # os.remove(file_path)
        
        return jsonify({
            'filename': filename,
            'analysis_report': analysis_result
        })
        
    except Exception as e:
        # Clean up file if it exists
        if 'file_path' in locals() and os.path.exists(file_path):
            os.remove(file_path)
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({"status": "healthy", "service": "crack-analysis-api"})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000, debug=True)
