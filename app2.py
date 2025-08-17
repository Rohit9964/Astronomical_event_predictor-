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

# Function to calculate lunar position
def calculate_lunar_position(date):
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
    return lunar_phase

@app.route('/', methods=['GET', 'POST'])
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

        # Calculate positions
        solar_alt, solar_azimuth = calculate_solar_position(pd.Timestamp(date), latitude, longitude)
        lunar_phase = calculate_lunar_position(date)

        return redirect(url_for('second_page', year=year, month=month, day=day, location=location_name,
                                solar_azimuth=solar_azimuth, lunar_phase=lunar_phase))

    return render_template('first_page.html')


@app.route('/second', methods=['GET', 'POST'])
def second_page():
    if request.method == 'POST':
        # Get user inputs
        solar_azimuth = float(request.form['solar_azimuth'])
        lunar_phase = float(request.form['lunar_phase'])

        # Get the year, month, day from the first page
        year = int(request.args['year'])
        month = int(request.args['month'])
        day = int(request.args['day'])

        # Prepare the input array with all 5 features
        input_data = [[solar_azimuth, lunar_phase, year, month, day]]

        # Load model and encoders
        model = joblib.load("astronomical_event.pkl")
        event_type_encoder = joblib.load("event_type_encoder.pkl")
        intensity_encoder = joblib.load("intensity_encoder.pkl")
        location_encoder = joblib.load("location_encoder.pkl")

        # Make the prediction
        prediction = model.predict(input_data)
        event_type = event_type_encoder.inverse_transform([prediction[0][0]])[0]
        intensity = intensity_encoder.inverse_transform([prediction[0][1]])[0]
        location = location_encoder.inverse_transform([prediction[0][2]])[0]

        # Return the results
        return jsonify({
            "Year": year,
            "Month": month,
            "Day": day,
            "Location": request.args['location'],
            "Predicted Event Type": event_type,
            "Predicted Intensity": intensity,
            "Predicted Location": location
        })

    # Prefill values for the form
    return render_template('second_page.html', year=request.args['year'], month=request.args['month'],
                           day=request.args['day'], location=request.args['location'],
                           solar_azimuth=request.args['solar_azimuth'],
                           lunar_phase=request.args['lunar_phase'])

if __name__ == '__main__':
    app.run(debug=True)