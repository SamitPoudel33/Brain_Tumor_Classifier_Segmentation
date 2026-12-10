MRI report demo (CPU)

From this folder, install dependencies ahead of time:
  python -m pip install -r requirements.txt

Start the browser app:
  python -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false

Use Single image to upload a JPG or PNG, or choose an example from demo-images/.
The examples are copies of correctly classified scans, picked for the walkthrough.
Use Batch report to run the model on every image in the bundled report subset.
The app runs on CPU and works offline once the dependencies are installed.
The terminal shows when the model loads, each single-image prediction, and
batch progress.

Windows (PowerShell, with Python 3.12 installed): open a terminal in this folder
and run these commands. They use the new venv directly; activation is optional.
  py -3.12 -m venv .venv
  .\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
  .\.venv\Scripts\python.exe -m pip install -r requirements.txt
  .\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false

Command-line checks:
  python demo.py
  python demo.py --image demo-images/glioma/Te-gl_10.jpg
