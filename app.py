import os
import numpy as np
from flask import Flask, render_template, request, url_for
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions

app = Flask(__name__)

# Folder to store uploaded images
UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Load model once
print("Loading model...")
model = MobileNetV2(weights='imagenet')

# Ensure upload folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    image_url = None

    if request.method == 'POST':
        file = request.files['image']

        if file:
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(filepath)

            # Prepare image for model
            img_for_model = image.load_img(filepath, target_size=(224, 224))
            x = image.img_to_array(img_for_model)
            x = np.expand_dims(x, axis=0)
            x = preprocess_input(x)

            # Prediction
            preds = model.predict(x)
            top_prediction = decode_predictions(preds, top=1)[0][0][1].lower()

            cat_keywords = ['cat', 'tabby', 'siamese', 'persian', 'tiger', 'lion']
            result = "CAT 🐱" if any(word in top_prediction for word in cat_keywords) else "DOG 🐶"

            # ✅ Proper URL for browser
            image_url = url_for('static', filename='uploads/' + file.filename)

    return render_template('index.html', result=result, image_url=image_url)


if __name__ == '__main__':
    app.run(debug=True)
