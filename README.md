# QuickCart Stockout Risk Dashboard

A web dashboard for the QuickCart academic inventory stockout-risk classification project.

## Stack
- Static HTML/CSS/JavaScript dashboard
- FastAPI Python serverless API
- Scikit-learn Logistic Regression pipeline (including preprocessing)
- Historical QuickCart merged dataset

## Local run
1. Create a Python environment and install `requirements.txt`.
2. Run: `uvicorn api.index:app --reload`
3. Open `http://127.0.0.1:8000/docs` for API docs. For the dashboard, serve `index.html` on a static server and configure same-origin API routes, or deploy to Vercel.

## Deploy
Push the complete folder contents to a GitHub repository and import that repository into Vercel. Keep the `api`, `data`, and `models` folders in the repository root.

## Important interpretation
The dashboard uses the supplied October 2026 historical dataset. Its prediction form selects a historical store/SKU/date record and runs the trained pipeline on its model inputs. It is a demonstration, not a live stock feed or a future-date forecast.
