from flask import Flask, request, jsonify, render_template  # type: ignore
from flask_cors import CORS  # type: ignore # Enable cross-origin requests if needed
import joblib  # type: ignore
import numpy as np  # type: ignore

# Initialize Flask app
app = Flask(__name__, template_folder='templates')
CORS(app)  # Enable CORS if running the frontend separately

# Load the model and label encoders
model = joblib.load("astronomical_event.pkl")
event_type_encoder = joblib.load("event_type_encoder.pkl")
intensity_encoder = joblib.load("intensity_encoder.pkl")
location_encoder = joblib.load("location_encoder.pkl")

@app.route('/')
def home():
    # Serve the frontend
    return render_template('index.html')  # Load index.html from the templates folder

@app.route('/predict', methods=['POST'])
def predict():
    # Get JSON data from request
    data = request.get_json()

    # Extract features from the JSON data
    try:
        year = int(data['Year'])
        month = int(data['Month'])
        day = int(data['Day'])
        lunar_position = float(data['Lunar_Position'])
        solar_position = float(data['Solar_Position'])
    except KeyError as e:
        return jsonify({'error': f'Missing feature: {e}'}), 400
    except ValueError:
        return jsonify({'error': 'Invalid input data type'}), 400

    # Prepare data for prediction
    input_data = np.array([[year, month, day, lunar_position, solar_position]])

    # Make prediction
    try:
        prediction = model.predict(input_data)

        # Decode predictions
        event_type = event_type_encoder.inverse_transform([prediction[0][0]])[0]
        intensity = intensity_encoder.inverse_transform([prediction[0][1]])[0]
        location = location_encoder.inverse_transform([prediction[0][2]])[0]

        # Return results as JSON
        return jsonify({
            'Predicted Event Type': event_type,
            'Predicted Intensity': intensity,
            'Predicted Location': location
        })
    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

# Run the app
if __name__ == '__main__':
    app.run(debug=True)
