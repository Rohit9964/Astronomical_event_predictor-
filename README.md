# 🌌 Astronomical Event Predictor

The **Astronomical Event Predictor** is a **machine learning + astronomy-based project** that predicts and visualizes upcoming astronomical events such as **solar/lunar positions, phases, and related phenomena**.

It uses astronomical data, ephemeris files, and trained ML models to provide location-based predictions.

-----

## 🚀 Features

  * **Solar & Lunar Position Calculation** – Computes altitude, azimuth, and phases using **Skyfield** ephemeris data.
  * **Event Prediction (ML-based)** – Uses trained models (`.pkl`) to predict astronomical events.
  * **Interactive Notebooks** – Includes Jupyter notebooks for step-by-step visualization of sun and moon positions.
  * **Location-Based** – Supports predictions using latitude/longitude from `location.csv`.

-----

## 🛠 Technologies Used

  * **Programming Language:** Python
  * **Astronomy Library:** [Skyfield](https://rhodesmill.org/skyfield/)
  * **Machine Learning:** Scikit-learn (trained models saved as `.pkl`)
  * **Data Handling:** Pandas, NumPy
  * **Visualization:** Matplotlib / Plotly

-----

## 📂 Project Structure

```
Astronomical_event_predictor-/
├── app.py / app2.py / app3.py / app4.py   # Main Python scripts
├── lunarsunposition.ipynb                 # Jupyter notebook for lunar/solar position
├── originalastronomicaleventtracker.ipynb # Event tracking notebook
├── astronomical_event.pkl                 # Trained ML model
├── encoder.pkl / label_encoder.pkl        # Encoders for categorical features
├── de421.bsp / de440s.bsp                 # Ephemeris files (Skyfield)
├── location.csv                           # Location dataset
```

-----

## ▶️ How to Run

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/Rohit9964/Astronomical_event_predictor-.git
    cd Astronomical_event_predictor-
    ```
2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
    (If `requirements.txt` is missing, install manually:)
    ```bash
    pip install numpy pandas scikit-learn matplotlib skyfield
    ```
3.  **Run the application:**
    ```bash
    python app.py
    ```
4.  **For Jupyter Notebooks:**
    ```bash
    jupyter notebook lunarsunposition.ipynb
    ```

-----

## 🤝 Contributing

Contributions are welcome\!

1.  Fork the repo.
2.  Create a new branch (`feature-xyz`).
3.  Commit changes and open a Pull Request.

-----

## 📜 License

This project is licensed under the MIT License.
