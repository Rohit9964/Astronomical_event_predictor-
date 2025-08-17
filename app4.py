from flask import Flask, request, render_template, redirect, url_for, jsonify # type: ignore
import pandas as pd # type: ignore
import joblib # type: ignore
from datetime import datetime
from skyfield.api import load, utc # type: ignore
from pvlib import solarposition # type: ignore

app = Flask(__name__)

# Function to calculate solar position
def calculate_solar_position(date, latitude, longitude):
    solar_pos = solarposition.get_solarposition(date, latitude, longitude)
    altitude = solar_pos['elevation'].iloc[0]
    azimuth = solar_pos['azimuth'].iloc[0]
    return altitude, azimuth

# Function to calculate lunar position and distance
def calculate_lunar_details(date):
    planets = load('de440s.bsp')
    earth = planets['earth']
    moon = planets['moon']
    sun = planets['sun']
    ts = load.timescale()
    t = ts.utc(date.year, date.month, date.day)

    moon_pos = earth.at(t).observe(moon).apparent()
    sun_pos = earth.at(t).observe(sun).apparent()
    moon_sun_angle = moon_pos.separation_from(sun_pos)
    lunar_phase = 180 - moon_sun_angle.degrees

    distance_to_moon = moon_pos.distance().km

    return lunar_phase, distance_to_moon
    
@app.route('/')
def home():
    return render_template('home.html')

@app.route('/first', methods=['GET', 'POST'])
def first_page():
    if request.method == 'POST':
        year = int(request.form['year'])
        month = int(request.form['month'])
        day = int(request.form['day'])
        location_name = request.form['location']
        date = datetime(year, month, day)

        # Load location data
        location_df = pd.read_csv("location.csv")
        location_data = location_df[location_df['Place'].str.lower() == location_name.lower()]

        if location_data.empty:
            return "Location not found. Please check the name and try again."

        latitude = location_data['Latitude'].values[0]
        longitude = location_data['Longitude'].values[0]

        # Calculate solar and lunar details
        solar_alt, solar_azimuth = calculate_solar_position(pd.Timestamp(date), latitude, longitude)
        lunar_phase, distance_to_moon = calculate_lunar_details(date)

        # Redirect to second page with data passed via URL
        return redirect(url_for('second_page2', 
                                year=year, 
                                month=month, 
                                day=day, 
                                location=location_name,
                                solar_altitude=solar_alt,
                                solar_azimuth=solar_azimuth,
                                lunar_phase=lunar_phase,
                                distance_to_moon=distance_to_moon))

    return render_template('first_page1.html')

@app.route('/second', methods=['GET', 'POST'])
def second_page2():
    if request.method == 'POST':
        # Get user inputs
        solar_azimuth = float(request.form['solar_azimuth'])
        lunar_phase = float(request.form['lunar_phase'])

        # Retrieve data passed from the first page
        year = int(request.args['year'])
        month = int(request.args['month'])
        day = int(request.args['day'])
        location = request.args['location']

        # Prepare the input array with required features
        input_data = [[year,month,day,lunar_phase,solar_azimuth]]

        # Load model and encoders
        model = joblib.load("astronomical_event.pkl")
        event_type_encoder = joblib.load("event_type_encoder.pkl")
        intensity_encoder = joblib.load("intensity_encoder.pkl")
        location_encoder = joblib.load("location_encoder.pkl")

        # Make predictions
        prediction = model.predict(input_data)
        event_type = event_type_encoder.inverse_transform([prediction[0][0]])[0]
        intensity = intensity_encoder.inverse_transform([prediction[0][1]])[0]
        location = location_encoder.inverse_transform([prediction[0][2]])[0]

        # Return prediction results
        return redirect(url_for('result1',
            year= year,
            month= month,
            day= day,
            predicted_event_type= event_type,
            predicted_intensity= intensity,
            predicted_location= location))
        

    # Display form with pre-filled data from URL query parameters
    return render_template(
        'second_page2.html',
        year=request.args['year'],
        month=request.args['month'],
        day=request.args['day'],
        location=request.args['location'],
        solar_altitude=request.args['solar_altitude'],
        solar_azimuth=request.args['solar_azimuth'],
        lunar_phase=request.args['lunar_phase'],
        distance_to_moon=request.args['distance_to_moon']
    )
@app.route('/result')
def result1():
    # Get values from the query parameters
    year = request.args.get('year')
    month = request.args.get('month')
    day = request.args.get('day')
    predicted_event_type = request.args.get('predicted_event_type')
    predicted_intensity = request.args.get('predicted_intensity')
    predicted_location = request.args.get('predicted_location')

    # Render the result page with prediction details
    return render_template('result1.html', 
                           year=year, month=month, day=day,
                           predicted_event_type=predicted_event_type,
                           predicted_intensity=predicted_intensity,
                           predicted_location=predicted_location)



if __name__ == '__main__':
    app.run(debug=True)