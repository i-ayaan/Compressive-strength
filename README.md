# Concrete strength predictor

Streamlit app + stacking model (UCI concrete data).

## Deploy on Streamlit Community Cloud (free)

1. Push this folder to a **GitHub** repository (include `data/Concrete_Data.xls` or your CSV).
2. Open [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. **New app** → pick the repo → **Main file path:** `app.py` → Deploy.

If the data file is missing on the server, the loader will try **OpenML** (needs outbound network).

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Docker

```bash
docker build -t concrete-app .
docker run -p 8501:8501 concrete-app
```

Then open `http://localhost:8501`.
