## Problem statement: 

A city operates a bike-sharing service.

Every day, the number of bikes rented changes based on factors such as:

    -Season
    -Month
    -Day of the week
    -Whether it is a holiday
    -Whether it is a working day
    -Weather conditions
    -Temperature
    -Feeling temperature
    -Humidity
    -Wind speed

The business wants to answer:

"Based on the previous 7 days of operational and weather information, how many bikes are likely to be rented tomorrow?"

Accurate demand forecasting can help the business:

    - Position bikes at the right locations
    - Plan redistribution operations
    - Allocate maintenance resources
    - Anticipate peak demand
    - Reduce bike shortages
    - Improve customer availability

2. Machine Learning Problem

This is a supervised time-series regression problem.

Input

The previous 7 days:

Day 1 → weather + calendar information
Day 2 → weather + calendar information
Day 3 → weather + calendar information
...
Day 7 → weather + calendar information
Output

The bike rental count on:

Day 8

So conceptually:

7 days of historical information
             ↓
          RNN model
             ↓
     Tomorrow's bike demand

The SimpleRNN layer is specifically designed to process sequential data; with return_sequences=True, the first RNN returns information for every timestep so that another recurrent layer can process the sequence.

3. What We Are Building

The final application will look like:

                 Bike Sharing Dataset
                          │
                          ▼
                    preprocess.py
                          │
             ┌────────────┴────────────┐
             │                         │
       Training data              Test data
             │                         │
             ▼                         ▼
       Feature scaling            Feature scaling
             │                         │
             ▼                         ▼
       7-day sequences          7-day sequences
             │                         │
             └────────────┬────────────┘
                          ▼
                       model.py
                          │
                          ▼
                    SimpleRNN Model
                          │
                          ▼
                       train.py
                          │
              ┌───────────┴───────────┐
              ▼                       ▼
          model.h5                RMSE
              │
              ▼
        predict.py
              │
              ▼
       Tomorrow's demand

Then we can put a Streamlit UI on top:

             Streamlit Application
                     │
          ┌──────────┴──────────┐
          ▼                     ▼
 Historical data           Prediction
                                │
                                ▼
                     "Expected demand:
                         4,823 bikes"

4. Recommended Project Structure

    bike-demand-rnn/
        │
        ├── data/
            │     └── bike.csv
            │
        ├── models/
            │   ├── model.h5
            │   ├── x_scaler.pkl
            │   └── y_scaler.pkl
        │
        ├── src/
            │   ├── __init__.py
            │   ├── preprocess.py
            │   ├── model.py
            │   ├── train.py
            │   ├── predict.py
            │   └── app.py
        │
        ├── pyproject.toml
        ├── uv.lock
        ├── README.md
        └── .gitignore
Why this structure?
    Folder/file	Purpose
    data/	Input dataset
    models/	Trained model and scalers
    src/	Python source code
    preprocess.py	Data preparation
    model.py	Neural-network architecture
    train.py	Training + evaluation
    predict.py	Prediction/inference
    app.py	Streamlit UI
    pyproject.toml	Project + dependencies
    uv.lock	Exact dependency versions
    README.md	Documentation

5. Step 1 — Install uv

    If uv is not installed, install it according to the official uv installation instructions.

    Then verify:

    uv --version

    You should get something similar to:

    uv 0.x.x

    uv provides commands such as uv init, uv add, uv sync, uv lock and uv run for managing Python projects.

6. Step 2 — Create the Project

    Open VS Code.

    Open a terminal:

    Terminal → New Terminal

    Then:

    mkdir bike-demand-rnn
    cd bike-demand-rnn

    Initialize the project:

    uv init

    Current uv creates a project configuration around pyproject.toml and can create/manage the project's .venv environment.

7. Step 3 — Select Python

    I recommend Python 3.11 for this beginner TensorFlow project.

    uv python install 3.11

    Then:

    uv python pin 3.11

    You should now have:

    .python-version
8. Step 4 — Add Dependencies

    Instead of creating the old:

    requirements.txt

    use:

    uv add numpy pandas scikit-learn joblib tensorflow streamlit matplotlib

    uv add updates the project dependencies and lockfile.

    Your pyproject.toml will contain dependencies similar to:

    [project]
    name = "bike-demand-rnn"
    version = "0.1.0"
    description = "Bike demand forecasting using SimpleRNN"
    requires-python = ">=3.11"
    dependencies = [
        "joblib",
        "matplotlib",
        "numpy",
        "pandas",
        "scikit-learn",
        "streamlit",
        "tensorflow",
    ]

    Then:

    uv sync

    This creates/synchronizes the environment.

### Understand the Dataset First

The important columns are:

    Column	Meaning
    dteday	Date
    season	Season
    yr	Year
    mnth	Month
    holiday	Holiday indicator
    weekday	Day of week
    workingday	Working/non-working day
    weathersit	Weather category
    temp	Normalized temperature
    atemp	Normalized feeling temperature
    hum	Humidity
    windspeed	Wind speed
    cnt	Total bike rentals

    The UCI documentation defines cnt as the total number of rental bikes, including casual and registered users.