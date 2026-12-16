# AquaSense AI — Water Quality Classification

A software-only machine-learning dashboard that classifies water samples as potable-like or non-potable-like using the Water Potability benchmark dataset.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```


GitHub stores the source code. Streamlit Community Cloud runs the Python app connected to that repository. GitHub Pages alone cannot run a Python/Streamlit backend.

## Dataset
The app retrieves the public Water Potability CSV from:
https://huggingface.co/datasets/kheejay88/water_potability

The app needs internet access at startup to fetch the dataset. If the data host is unavailable, download `water_potability.csv` from that source and upload it to the app's `data/` folder, then change the `load_data()` function in `app.py` to:
```python
return pd.read_csv("data/water_potability.csv")
```

Expected columns:
`ph, Hardness, Solids, Chloramines, Sulfate, Conductivity, Organic_carbon, Trihalomethanes, Turbidity, Potability`

## Features
- Dashboard overview and dataset distribution
- Single-sample manual prediction
- Batch CSV prediction and downloadable results
- Comparison of Random Forest, Extra Trees and Logistic Regression
- Confusion matrix and correlation heatmap

## Important limitation
This is an academic machine-learning demonstration. It predicts labels learned from a benchmark dataset; it does not certify drinking-water safety. Use accredited laboratory testing and applicable standards for real-world decisions.

## Suggested citation
Water Potability dataset, hosted on Hugging Face: https://huggingface.co/datasets/kheejay88/water_potability
