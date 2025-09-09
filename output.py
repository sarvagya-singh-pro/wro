from graphviz import Digraph

dot = Digraph(comment='MobileNetV2 Crack Detection Model Architecture')
dot.attr(rankdir='LR', size='17,10', ratio='fill', margin='0.2', dpi='150')  # Horizontal, MacBook 13-inch size (~2560x1600px at 150 DPI)
dot.attr('graph', bgcolor='white', fontcolor='black', fontsize='18', splines='curved')  # White background, curved arrows
dot.attr('node', shape='box', style='filled', fillcolor='darkgreen', fontcolor='white', fontsize='12', width='2', height='0.8')  # Dark green nodes, white text
dot.attr('edge', color='darkgreen', penwidth='2', style='solid')  # Dark green curved edges

dot.node('A', 'Input Images\n224x224x3\n(Decks, Walls, Pavements)')
dot.node('B', 'Data Augmentation\nRotation, Flip, Zoom, Brightness\n(Training Only)')

dot.node('C', 'MobileNetV2\n154 Layers, ImageNet Weights\n(Frozen Initially, Last 30 Unfrozen)', width='2.5')
dot.node('D', 'Global Average\nPooling 2D')
dot.node('E', 'Dense\n256 Units, ReLU')
dot.node('F', 'Dropout\nRate = 0.5')
dot.node('G', 'Output\n1 Unit, Sigmoid\n(Crack/No-Crack)')

dot.node('H', 'Training\nInitial: Frozen Base, Adam (lr=0.001)\nFine-tuning: Unfreeze Last 30 Layers, Adam (lr=0.0001)\nCallbacks: Checkpoint, EarlyStopping, ReduceLROnPlateau', width='3', height='1.2')
dot.node('I', 'Evaluation\nMetrics: Accuracy, Precision, Recall, AUC\nVisualizations: Confusion Matrix, ROC, Precision-Recall', width='3', height='1.2')

dot.node('J', 'Mobile Deployment\nTFLite Model\nQuantized TFLite Model')
dot.edges(['AB', 'BC', 'CD', 'DE', 'EF', 'FG', 'GH', 'HI', 'IJ'])

# Add title with hyperparameters
dot.attr('graph', label='MobileNetV2 Crack Detection Model\nIMG_SIZE=224, BATCH_SIZE=32, EPOCHS=15, Binary Crossentropy Loss, GPU (Metal)', labelloc='t', fontcolor='black')

# Render the diagram to a file
output_file = 'mobilenet_crack_detection_architecture'
dot.render(output_file, format='png', cleanup=True)

print(f"Diagram saved as {output_file}.png")