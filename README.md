# Urdu Podcast Emotion Analyzer

Deep Learning Course Project — FAST-NUCES.

## Features

- Podcast CSV upload
- Input validation
- Multilingual XLM-R text embeddings
- Seven-class emotion prediction
- Five-minute emotion trends
- Clip-level emotion timeline
- Downloadable predictions
- Cached model loading
- CPU inference

## Run locally

pip install -r requirements.txt

streamlit run app.py

## Required CSV columns

- start_s
- transcript

## Limitations

This is a research prototype with limited minority-class
emotion recognition. The model was trained on noisy weak
annotations using focal loss and balanced sampling.

No course dataset, audio or human annotations are included
in this repository.
"# urdu-podcasts-emotion-embedding-genre-analysis" 
