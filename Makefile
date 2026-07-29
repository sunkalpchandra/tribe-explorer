.PHONY: setup data api web dev clean

setup:            ## Install backend + frontend dependencies
	cd backend && python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
	cd frontend && npm install

data:             ## Regenerate the demo corpus (artifact + embeddings)
	cd backend && .venv/bin/python scripts/generate_dataset.py

api:              ## Run the FastAPI service on :8000
	cd backend && .venv/bin/uvicorn app.main:app --reload --port 8000

web:              ## Run the Next.js app on :3000
	cd frontend && npm run dev

dev:              ## Run both (backend in the background)
	cd backend && .venv/bin/uvicorn app.main:app --port 8000 & \
	cd frontend && npm run dev

clean:
	rm -rf frontend/.next backend/**/__pycache__
