# Siliguri AQI Predictor

Local prototype with a FastAPI/Uvicorn backend and a Streamlit frontend.

## Run it

Open two terminals in this project folder. If using a regular Python environment, install the packages once:

```powershell
python -m pip install -r requirements.txt
```

Start the API in the first terminal:

```powershell
python run_backend.py
```

Start the frontend in the second terminal:

```powershell
python run_frontend.py
```

Open <http://127.0.0.1:8501> for the app. FastAPI's interactive API documentation is at <http://127.0.0.1:8000/docs>.

## API

`POST /predict` accepts pollutant concentrations in the following JSON format:

```json
{
  "PM2.5": 35,
  "PM10": 55,
  "NO2": 20,
  "NH3": 10,
  "CO": 40,
  "SO2": 12,
  "O3": 20
}
```

The response includes the predicted AQI category and the model's class probability for that prediction.

## Scope

The model was trained on 623 complete hourly records from Siliguri in April 2025. It classifies the AQI category from same-hour pollutant readings; it does not forecast future AQI. Validate it on more months and cities before treating it as a general India-wide model.
