import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk, ImageOps
import tensorflow as tf
import numpy as np
import cv2
from pathlib import Path
import threading
import os


class InfractoApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Infracto - Wall Crack Detection System")
        self.root.geometry("1200x800")
        self.root.configure(bg="#1a1a2e")
        
        # Initialize variables
        self.model = None
        self.current_image = None
        self.image_path = None
        self.photo_reference = None
        self.model_input_size = (100, 100)  # FIXED: Your model uses 100x100, not 224x224
        
        # Configure colors
        self.colors = {
            'bg_primary': '#1a1a2e',
            'bg_secondary': '#16213e',
            'bg_accent': '#0f3460',
            'text_primary': '#ffffff',
            'text_secondary': '#b0bec5',
            'accent': '#e94560',
            'success': '#4caf50',
            'warning': '#ff9800'
        }
        
        # Load model with compatibility fix
        self.load_model()
        
        # Create GUI
        self.create_widgets()
        
        # Center window
        self.center_window()
    
    def center_window(self):
        """Center the window on screen"""
        self.root.update_idletasks()
        width = self.root.winfo_width()
        height = self.root.winfo_height()
        x = (self.root.winfo_screenwidth() // 2) - (width // 2)
        y = (self.root.winfo_screenheight() // 2) - (height // 2)
        self.root.geometry(f'{width}x{height}+{x}+{y}')
    
    def create_custom_depthwise_conv2d(self, **kwargs):
        """Custom DepthwiseConv2D that filters out incompatible 'groups' parameter"""
        if 'groups' in kwargs:
            print(f"Filtering out 'groups' parameter: {kwargs['groups']}")
            del kwargs['groups']
        
        return tf.keras.layers.DepthwiseConv2D(**kwargs)
    
    def create_custom_conv2d_transpose(self, **kwargs):
        """Custom Conv2DTranspose that filters out incompatible 'groups' parameter"""
        if 'groups' in kwargs:
            print(f"Filtering out 'groups' parameter from Conv2DTranspose: {kwargs['groups']}")
            del kwargs['groups']
        
        return tf.keras.layers.Conv2DTranspose(**kwargs)
    
    def load_model(self):
        """Load the MobileNetV2 model with compatibility fixes"""
        model_path = "MobileNetV2.h5"
        
        if not Path(model_path).exists():
            messagebox.showerror("Model Not Found", 
                               f"Model file '{model_path}' not found. Please ensure the model file is in the same directory as this script.")
            self.model = None
            return
        
        print(f"TensorFlow version: {tf.__version__}")
        print("Attempting to load model with compatibility fixes...")
        
        try:
            # Create custom objects to handle compatibility issues
            custom_objects = {
                'DepthwiseConv2D': self.create_custom_depthwise_conv2d,
                'Conv2DTranspose': self.create_custom_conv2d_transpose,
            }
            
            print("Loading model with custom objects...")
            self.model = tf.keras.models.load_model(model_path, custom_objects=custom_objects)
            print("✅ Model loaded successfully!")
            
            # Get the actual input shape from the model
            input_shape = self.model.input_shape
            print(f"Model input shape: {input_shape}")
            
            # Extract the height and width (assuming format is (None, height, width, channels))
            if len(input_shape) == 4:
                self.model_input_size = (input_shape[1], input_shape[2])
                print(f"✅ Using model input size: {self.model_input_size}")
            
            # Verify model can make predictions with correct input size
            test_input = np.random.random((1, self.model_input_size[0], self.model_input_size[1], 3)).astype(np.float32)
            test_prediction = self.model.predict(test_input, verbose=0)
            print(f"✅ Model verification successful! Input: {test_input.shape}, Output: {test_prediction.shape}")
            
            return
                
        except Exception as load_error:
            print(f"❌ Model loading failed: {load_error}")
            
            # Try alternative loading method
            try:
                print("Trying alternative loading method...")
                
                self.model = tf.keras.models.load_model(
                    model_path, 
                    custom_objects=custom_objects,
                    compile=False
                )
                
                # Get input shape
                input_shape = self.model.input_shape
                print(f"Model input shape: {input_shape}")
                
                if len(input_shape) == 4:
                    self.model_input_size = (input_shape[1], input_shape[2])
                    print(f"✅ Using model input size: {self.model_input_size}")
                
                # Manually compile the model
                self.model.compile(
                    optimizer='adam',
                    loss='categorical_crossentropy',
                    metrics=['accuracy']
                )
                
                print("✅ Model loaded successfully with compile=False!")
                
                # Test prediction
                test_input = np.random.random((1, self.model_input_size[0], self.model_input_size[1], 3)).astype(np.float32)
                test_prediction = self.model.predict(test_input, verbose=0)
                print(f"✅ Model verification successful! Input: {test_input.shape}, Output: {test_prediction.shape}")
                
                return
                
            except Exception as alt_error:
                print(f"❌ Alternative loading also failed: {alt_error}")
                messagebox.showerror("Model Error", 
                                   f"Failed to load model with both methods:\n\n"
                                   f"Method 1: {str(load_error)[:200]}...\n\n"
                                   f"Method 2: {str(alt_error)[:200]}...")
                self.model = None
    
    def create_widgets(self):
        """Create and arrange GUI widgets"""
        # Main container
        main_frame = tk.Frame(self.root, bg=self.colors['bg_primary'])
        main_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)
        
        # Title section
        title_frame = tk.Frame(main_frame, bg=self.colors['bg_primary'])
        title_frame.pack(fill=tk.X, pady=(0, 20))
        
        title_label = tk.Label(title_frame, 
                              text="INFRACTO",
                              font=('Arial', 28, 'bold'),
                              fg=self.colors['accent'],
                              bg=self.colors['bg_primary'])
        title_label.pack()
        
        subtitle_label = tk.Label(title_frame,
                                 text="Wall Crack Detection System",
                                 font=('Arial', 12),
                                 fg=self.colors['text_secondary'],
                                 bg=self.colors['bg_primary'])
        subtitle_label.pack()
        
        # Content area
        content_frame = tk.Frame(main_frame, bg=self.colors['bg_primary'])
        content_frame.pack(fill=tk.BOTH, expand=True)
        
        # Left panel - Image display
        left_panel = tk.LabelFrame(content_frame, 
                                  text="Image Preview",
                                  bg=self.colors['bg_secondary'],
                                  fg=self.colors['text_primary'],
                                  font=('Arial', 11, 'bold'),
                                  padx=10, pady=10)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        # Image canvas
        self.image_canvas = tk.Canvas(left_panel, 
                                     bg=self.colors['bg_accent'],
                                     highlightthickness=2,
                                     highlightbackground=self.colors['text_secondary'],
                                     width=650,
                                     height=500)
        self.image_canvas.pack(expand=True, padx=5, pady=5)
        
        # Show initial placeholder
        self.show_placeholder()
        
        # Right panel - Controls
        right_panel = tk.LabelFrame(content_frame,
                                   text="Controls & Analysis",
                                   bg=self.colors['bg_secondary'],
                                   fg=self.colors['text_primary'],
                                   font=('Arial', 11, 'bold'),
                                   width=320,
                                   padx=10, pady=10)
        right_panel.pack(side=tk.RIGHT, fill=tk.Y, padx=(10, 0))
        right_panel.pack_propagate(False)
        
        # Controls section
        controls_frame = tk.Frame(right_panel, bg=self.colors['bg_secondary'])
        controls_frame.pack(fill=tk.X, pady=(10, 0))
        
        # Model status with input size info
        if self.model:
            model_status = "✅ Model Loaded Successfully"
            model_color = self.colors['success']
            model_detail = f"Input Size: {self.model_input_size[0]}x{self.model_input_size[1]} | TF {tf.__version__}"
        else:
            model_status = "❌ Model Loading Failed"
            model_color = self.colors['accent']
            model_detail = "Check console for details"
        
        status_label = tk.Label(controls_frame,
                              text=model_status,
                              font=('Arial', 10, 'bold'),
                              fg=model_color,
                              bg=self.colors['bg_secondary'])
        status_label.pack(pady=(0, 5))
        
        detail_label = tk.Label(controls_frame,
                               text=model_detail,
                               font=('Arial', 8),
                               fg=self.colors['text_secondary'],
                               bg=self.colors['bg_secondary'])
        detail_label.pack(pady=(0, 15))
        
        # Upload button
        self.upload_btn = tk.Button(controls_frame,
                                   text="📁 Upload Image",
                                   command=self.upload_image,
                                   bg=self.colors['accent'],
                                   fg=self.colors['text_primary'],
                                   font=('Arial', 12, 'bold'),
                                   relief=tk.FLAT,
                                   pady=10,
                                   cursor="hand2",
                                   activebackground='#d63851',
                                   width=25)
        self.upload_btn.pack(fill=tk.X, pady=8)
        
        # Analyze button
        self.analyze_btn = tk.Button(controls_frame,
                                    text="🔍 Analyze for Cracks",
                                    command=self.analyze_image,
                                    bg=self.colors['warning'],
                                    fg=self.colors['text_primary'],
                                    font=('Arial', 12, 'bold'),
                                    relief=tk.FLAT,
                                    pady=10,
                                    cursor="hand2",
                                    state=tk.DISABLED,
                                    activebackground='#f57c00',
                                    width=25)
        self.analyze_btn.pack(fill=tk.X, pady=8)
        
        # Progress bar
        self.progress = ttk.Progressbar(controls_frame, mode='indeterminate')
        
        # Separator
        separator = tk.Frame(controls_frame, height=2, bg=self.colors['accent'])
        separator.pack(fill=tk.X, pady=20)
        
        # Results section
        results_frame = tk.Frame(right_panel, bg=self.colors['bg_secondary'])
        results_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        self.create_results_display(results_frame)
        
        # Status bar
        status_frame = tk.Frame(right_panel, bg=self.colors['bg_accent'], relief=tk.RAISED, bd=1)
        status_frame.pack(fill=tk.X, side=tk.BOTTOM)
        
        self.status_var = tk.StringVar(value="Ready" if self.model else "Model not loaded - check console")
        status_display = tk.Label(status_frame,
                                textvariable=self.status_var,
                                font=('Arial', 9),
                                fg=self.colors['text_primary'],
                                bg=self.colors['bg_accent'])
        status_display.pack(pady=8)
    
    def show_placeholder(self):
        """Show placeholder text on canvas"""
        self.image_canvas.delete("all")
        self.image_canvas.update()
        
        canvas_width = self.image_canvas.winfo_width()
        canvas_height = self.image_canvas.winfo_height()
        
        if canvas_width <= 1:
            canvas_width = 650
        if canvas_height <= 1:
            canvas_height = 500
        
        self.image_canvas.create_text(canvas_width//2, canvas_height//2,
                                     text="No image selected\n\nClick 'Upload Image' to begin",
                                     fill=self.colors['text_secondary'],
                                     font=('Arial', 14),
                                     justify=tk.CENTER)
    
    def create_results_display(self, parent):
        """Create results display widgets"""
        results_title = tk.Label(parent,
                                text="Analysis Results",
                                font=('Arial', 12, 'bold'),
                                fg=self.colors['text_secondary'],
                                bg=self.colors['bg_secondary'])
        results_title.pack(pady=(10, 15))
        
        # Prediction result
        pred_label = tk.Label(parent,
                             text="Prediction:",
                             font=('Arial', 10, 'bold'),
                             fg=self.colors['text_secondary'],
                             bg=self.colors['bg_secondary'])
        pred_label.pack(anchor=tk.W, pady=(0, 5))
        
        self.prediction_frame = tk.Frame(parent, bg=self.colors['bg_accent'], relief=tk.RAISED, bd=1)
        self.prediction_frame.pack(fill=tk.X, pady=(0, 15))
        
        self.prediction_label = tk.Label(self.prediction_frame,
                                        text="No analysis performed",
                                        font=('Arial', 11, 'bold'),
                                        fg=self.colors['text_primary'],
                                        bg=self.colors['bg_accent'],
                                        wraplength=250)
        self.prediction_label.pack(pady=12)
        
        # Confidence result
        conf_label = tk.Label(parent,
                             text="Confidence:",
                             font=('Arial', 10, 'bold'),
                             fg=self.colors['text_secondary'],
                             bg=self.colors['bg_secondary'])
        conf_label.pack(anchor=tk.W, pady=(0, 5))
        
        self.confidence_frame = tk.Frame(parent, bg=self.colors['bg_accent'], relief=tk.RAISED, bd=1)
        self.confidence_frame.pack(fill=tk.X)
        
        self.confidence_label = tk.Label(self.confidence_frame,
                                        text="---%",
                                        font=('Arial', 11, 'bold'),
                                        fg=self.colors['text_primary'],
                                        bg=self.colors['bg_accent'])
        self.confidence_label.pack(pady=12)
    
    def upload_image(self):
        """Handle image upload"""
        if not self.model:
            messagebox.showwarning("No Model", "Model failed to load. Please check the console for error details and fix the model loading issue first.")
            return
        
        # File types for image selection
        file_types = [
            ('Image files', '*.jpg *.jpeg *.png *.bmp *.tiff *.gif'),
            ('JPEG files', '*.jpg *.jpeg'),
            ('PNG files', '*.png'),
            ('All files', '*.*')
        ]
        
        try:
            file_path = filedialog.askopenfilename(
                title="Select an image for crack detection",
                filetypes=file_types,
                initialdir=os.getcwd()
            )
            
            self.root.update()
            
            if not file_path:
                self.status_var.set("Upload cancelled")
                return
            
            if not os.path.exists(file_path):
                messagebox.showerror("Error", "Selected file does not exist.")
                return
            
            # Validate image
            try:
                test_image = Image.open(file_path)
                test_image.verify()
                test_image.close()
            except Exception as img_error:
                messagebox.showerror("Error", f"Invalid image file: {str(img_error)}")
                return
            
            # Load and display image
            self.image_path = file_path
            self.display_image(file_path)
            
            # Enable analyze button
            self.analyze_btn.config(state=tk.NORMAL)
            filename = os.path.basename(file_path)
            self.status_var.set(f"Loaded: {filename}")
            
            # Reset results
            self.reset_results()
            
            print(f"✅ Successfully loaded image: {file_path}")
            
        except Exception as e:
            error_msg = f"Failed to upload image: {str(e)}"
            print(f"❌ {error_msg}")
            messagebox.showerror("Upload Error", error_msg)
            self.status_var.set("Upload failed")
    
    def display_image(self, image_path):
        """Display image on canvas with proper sizing"""
        try:
            # Load image
            image = Image.open(image_path)
            
            # Get canvas dimensions
            self.image_canvas.update_idletasks()
            canvas_width = self.image_canvas.winfo_width()
            canvas_height = self.image_canvas.winfo_height()
            
            if canvas_width <= 1:
                canvas_width = 650
            if canvas_height <= 1:
                canvas_height = 500
            
            # Calculate scaling
            image_width, image_height = image.size
            margin = 40
            scale_x = (canvas_width - margin) / image_width
            scale_y = (canvas_height - margin) / image_height
            scale = min(scale_x, scale_y, 1.0)
            
            # Resize image
            new_width = int(image_width * scale)
            new_height = int(image_height * scale)
            image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
            
            # Convert to PhotoImage
            self.photo_reference = ImageTk.PhotoImage(image)
            
            # Display on canvas
            self.image_canvas.delete("all")
            x = (canvas_width - new_width) // 2
            y = (canvas_height - new_height) // 2
            self.image_canvas.create_image(x, y, anchor=tk.NW, image=self.photo_reference)
            
            print(f"Image displayed: {image_width}x{image_height} -> {new_width}x{new_height}")
            
        except Exception as e:
            messagebox.showerror("Display Error", f"Failed to display image: {str(e)}")
            self.show_placeholder()
    
    def reset_results(self):
        """Reset results display"""
        self.prediction_label.config(text="No analysis performed", fg=self.colors['text_primary'])
        self.confidence_label.config(text="---%", fg=self.colors['text_primary'])
        self.prediction_frame.config(bg=self.colors['bg_accent'])
        self.confidence_frame.config(bg=self.colors['bg_accent'])
    
    def analyze_image(self):
        """Analyze image for cracks"""
        if not self.image_path:
            messagebox.showwarning("Warning", "Please upload an image first.")
            return
        
        if not self.model:
            messagebox.showwarning("Warning", "Model not loaded. Cannot perform analysis.")
            return
        
        # Start analysis in separate thread
        analysis_thread = threading.Thread(target=self.perform_analysis, daemon=True)
        analysis_thread.start()
    
    def perform_analysis(self):
        """Perform crack detection analysis"""
        try:
            self.root.after(0, self.start_analysis_ui)
            
            # FIXED: Preprocess image with correct input size
            image = cv2.imread(self.image_path)
            if image is None:
                raise ValueError("Could not read image file")
            
            # FIXED: Use the model's actual input size instead of hardcoded 224x224
            target_size = self.model_input_size
            print(f"Resizing image to {target_size} (model input size)")
            
            image = cv2.resize(image, target_size)  # Use model's input size
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = image.astype('float32') / 255.0
            image = np.expand_dims(image, axis=0)
            
            print(f"Preprocessed image shape: {image.shape}")
            
            # Make prediction
            prediction = self.model.predict(image, verbose=0)
            print(f"Prediction output: {prediction}")
            
            # Process results
            confidence = float(np.max(prediction))
            predicted_class = np.argmax(prediction)
            
            print(f"Predicted class: {predicted_class}, Confidence: {confidence}")
            
            # Determine result
            if predicted_class == 1:
                result = "🚨 CRACK DETECTED"
                color = self.colors['text_primary']
                bg_color = self.colors['accent']
            else:
                result = "✅ NO CRACK DETECTED"
                color = self.colors['text_primary']
                bg_color = self.colors['success']
            
            self.root.after(0, lambda: self.finish_analysis_ui(result, confidence, color, bg_color))
            
        except Exception as e:
            error_msg = f"Analysis failed: {str(e)}"
            print(f"❌ {error_msg}")
            self.root.after(0, lambda: self.handle_analysis_error(error_msg))
    
    def start_analysis_ui(self):
        """Update UI when analysis starts"""
        self.progress.pack(fill=tk.X, pady=5)
        self.progress.start()
        self.status_var.set("Analyzing image...")
        self.analyze_btn.config(state=tk.DISABLED)
        self.upload_btn.config(state=tk.DISABLED)
    
    def finish_analysis_ui(self, result, confidence, color, bg_color):
        """Update UI when analysis finishes"""
        self.progress.stop()
        self.progress.pack_forget()
        self.analyze_btn.config(state=tk.NORMAL)
        self.upload_btn.config(state=tk.NORMAL)
        self.status_var.set("Analysis complete")
        
        # Update results
        self.prediction_label.config(text=result, fg=color)
        self.confidence_label.config(text=f"{confidence*100:.1f}%")
        self.prediction_frame.config(bg=bg_color)
        self.confidence_frame.config(bg=bg_color)
    
    def handle_analysis_error(self, error_msg):
        """Handle analysis errors"""
        self.progress.stop()
        self.progress.pack_forget()
        self.analyze_btn.config(state=tk.NORMAL)
        self.upload_btn.config(state=tk.NORMAL)
        self.status_var.set("Analysis failed")
        messagebox.showerror("Analysis Error", error_msg)


def main():
    """Main function to run the application"""
    try:
        root = tk.Tk()
        app = InfractoApp(root)
        
        def on_closing():
            root.quit()
            root.destroy()
        
        root.protocol("WM_DELETE_WINDOW", on_closing)
        root.mainloop()
        
    except Exception as e:
        print(f"❌ Application error: {e}")
        if 'root' in locals():
            messagebox.showerror("Application Error", f"Failed to start application: {str(e)}")


if __name__ == "__main__":
    main()
