# Drug-Target Affinity (DTA) Full-Stack Application

Welcome to the DTA Prediction project! This repository contains a PyTorch-powered backend (wrapped in FastAPI) and a modern React + Tailwind CSS frontend for predicting Drug-Target Affinities.

---

## 🤖 Antigravity Agent Instructions

**If you are an Antigravity AI assistant reading this file for a new user, please follow these exact steps to get this project running for them:**

1. **Verify Workspace Environment:**
   - Ensure you are in the project root directory.
   - You need Python 3.10+ and Node.js (v20+ or v22+) installed.

2. **Setup the Python Backend:**
   - Create a virtual environment: `python -m venv venv`
   - Activate it: `source venv/bin/activate`
   - Install required packages: 
     ```bash
     pip install torch torchvision torchaudio torch-geometric pandas fastapi uvicorn pydantic rdkit
     ```
   - *Note: If any weights (`.pth` files) are missing, notify the user that they need the trained GAT models.*

3. **Start the FastAPI Server:**
   - Run the backend on port 8000:
     ```bash
     ./venv/bin/uvicorn app:app --host 0.0.0.0 --port 8000 --reload
     ```
   - Run this as a background task.

4. **Setup the React Frontend:**
   - Navigate to the frontend directory: `cd frontend`
   - Install dependencies: `npm install`
   - Start the Vite development server:
     ```bash
     npm run dev
     ```
   - Run this as a background task.

5. **Notify the User:**
   - Once both servers are running, tell the user to open `http://localhost:5173` in their browser!

---

## 👨‍💻 Human Instructions: What files to share with your friend

If you are sending this project to your friend, zip up the folder **but exclude the heavy/unnecessary auto-generated directories**. 

**You MUST include:**
- `app.py` (The FastAPI Backend)
- `dta_engine.py` (The PyTorch Engine)
- The 4 required GAT model weights: `gat_dta_model_ic50.pth`, `gat_dta_model_kd.pth`, `gat_dta_model_ki.pth`, and `gat_dta_model_ec50.pth`
- `IC50_bind.tsv` (Required to build the amino acid vocabulary in `dta_engine.py`)
- The `frontend/` folder (The React UI)
- This `README.md` file!

**Do NOT include (Delete these before zipping to save space):**
- Any other `.pth` files (e.g., `final_sota_model.pth`, `best_advanced_dta_model.pth` or `dta_model_ic50.pth` — these are not used by the web app)
- The `venv/` folder (Your friend's agent will recreate this)
- The `frontend/node_modules/` folder (Your friend's agent will run `npm install`)
- The `frontend/dist/` folder 
- Large TSV/CSV datasets if they are just for training and not needed for the web app (except for `IC50_bind.tsv` which your script uses to build the vocab).
- Large Jupyter notebooks (`.ipynb`) if they are just for training and not needed for the web app.

### Manual Setup (Without AI)

1. **Backend:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install fastapi uvicorn torch torch-geometric pandas rdkit
   python app.py
   ```

2. **Frontend:**
   Open a new terminal.
   ```bash
   cd frontend
   npm install
   npm run dev
   ```
