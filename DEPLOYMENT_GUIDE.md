# GitHub & Vercel Deployment Guide

> **Note:** This web application is **Vercel-ready** and tested locally, but has **not** yet been deployed to a live Vercel URL. Follow the steps below to deploy it in under 3 minutes.

## Architecture Note (Why This Setup Works on Vercel)
Vercel Python Serverless Functions enforce a 250 MB unzipped bundle limit, which makes bundling full `scikit-learn` + `scipy` + `numpy` wheels fragile. Therefore:
1. `web_app/api/predict.py` uses **zero external dependencies** (pure Python stdlib) implementing a calibrated risk-scoring engine derived from our EDA risk tables and Gradient Boosting feature importances.
2. `web_app/app.js` calls `/api/predict` on Vercel and falls back seamlessly to an identical client-side scorer if opened offline.
3. For exact full `.joblib` scikit-learn model inference in production, host `src/predict.py` behind FastAPI on Render, Railway, or Hugging Face Spaces and update the `fetch()` URL in `web_app/app.js`.

## Step-by-Step Deployment via GitHub + Vercel
1. Push this entire repository to a public or private GitHub repository.
2. Log in to https://vercel.com and click **Add New... -> Project**.
3. Import your GitHub repository.
4. Under **Root Directory**, click **Edit** and select `web_app`.
5. Leave Build Command empty (static + Python serverless API) and click **Deploy**.
6. Once deployed, test the interactive predictor and verify `/api/predict` returns HTTP 200 JSON.
