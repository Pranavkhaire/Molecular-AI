# 13 - Installation and Execution

This guide provides step-by-step instructions for setting up and running the complete Molecular AI Platform on a local machine.

---

## 1. Prerequisites
Ensure the following are installed on your system before proceeding:
- **Python:** Version 3.10 or higher.
- **Node.js:** Version 20 or higher.
- **Git:** For repository cloning.

## 2. Setting Up the Backend (Python/PyTorch)

The backend handles all heavy lifting, including RDKit processing and PyTorch model inference.

1. **Open a terminal** and navigate to the project root directory (`Molecular-AI`).
2. **Create a virtual environment** to isolate dependencies:
   ```bash
   python -m venv .venv
   ```
3. **Activate the virtual environment:**
   - *Mac/Linux:* `source .venv/bin/activate`
   - *Windows:* `.venv\Scripts\activate`
4. **Install the backend dependencies:**
   *(Note: The exact dependencies required based on the project files include standard ML tools).*
   ```bash
   pip install torch torchvision torchaudio torch-geometric pandas fastapi uvicorn pydantic rdkit scikit-learn
   ```
5. **Start the FastAPI Server:**
   ```bash
   python backend/main.py
   ```
   *The backend is now running locally at `http://0.0.0.0:8000`. Leave this terminal open.*

## 3. Setting Up the Frontend (React)

The frontend provides the interactive 3D UI and dashboards.

1. **Open a NEW terminal window** (do not close the backend terminal).
2. **Navigate into the frontend folder:**
   ```bash
   cd frontend
   ```
3. **Install the Node dependencies** (defined in `package.json`):
   ```bash
   npm install
   ```
4. **Start the Vite Development Server:**
   ```bash
   npm run dev
   ```
   *The frontend is now running, typically at `http://localhost:5173`.*

## 4. Testing the Application

1. Open your web browser and navigate to `http://localhost:5173`.
2. In the SMILES input box, type a test molecule, for example, Aspirin: `CC(=O)Oc1ccccc1C(=O)O`.
3. Click **"Analyze Molecule"**. You should see the molecule spin in 3D, confirming the frontend is successfully communicating with the RDKit backend.
4. Select **ToxCast** from the dropdown menu and click **"Run AI Prediction"**.
5. Within seconds, the ToxCast Dashboard should render a bar chart showing the predicted toxicity probabilities across the various EPA assays, confirming that the PyTorch model weights have successfully loaded and executed.
