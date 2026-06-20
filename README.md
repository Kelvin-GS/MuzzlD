# MuzzlD
## Open-set biometric cattle verification system

MuzzlD is a biometric verification system developed for a third-year computer science project. It identifies cattle by the unique ridge patterns on their muzzles using an open-set deep metric learning approach.

The system splits the workload between a client and a server. This keeps heavy machine-learning processing off the phone, so local inference stays fast without needing a cloud database for the MVP.

## System architecture

The stack is split into three main parts:

The frontend is a Flutter application that handles user logins, takes muzzle photos using the device camera, and displays the match results.

The backend is a Python FastAPI server that receives the uploaded images. It uses a pre-trained PyTorch ResNet50 model to extract a feature vector from each image.

Finally, a local index saves these vectors into NumPy (`.npy`) matrices and stores the animal's ID and owner details in a JSON file. The system calculates matches by running cosine similarity on the vectors.

## Tech stack

**Frontend**
* Framework: Flutter
* Packages: `camera` (hardware API access), `dio` / `http` (network requests)

**Backend**
* Framework: FastAPI
* AI engine: PyTorch (`torchvision.models.resnet50`)
* Math: NumPy and SciPy (`scipy.spatial.distance.cosine`)
* Database: Local JSON

## Project structure

 
```text
muzzld/
├── backend/
│   ├── app/
│   │   ├── main.py           # API routes
│   │   ├── engine.py         # Feature extraction and math
│   │   └── config.py         # System constants
│   ├── data/
│   │   ├── registry.json     # Animal profiles
│   │   └── vectors.npy       # Saved feature vectors
│   ├── requirements.txt      # Python dependencies
│   └── README.md
│
├── frontend/
│   ├── lib/
│   │   ├── main.dart         # App entry point
│   │   ├── screens/          # UI views
│   │   └── services/         # API networking logic
│   ├── pubspec.yaml          # Flutter dependencies
│   └── README.md
└── README.md
```

## Quick start

Prerequisites:
* Flutter SDK
* Python 3.10 or higher
* A phone or simulator connected to the same Wi-Fi network as your computer.

### 1. Start the server

Open the server directory, create a virtual environment, install the required packages, and run the server:

 
```bash
cd backend
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
*Note: Running with `--host 0.0.0.0` exposes the server so your phone can reach it over your local network.*

### 2. Run the mobile app

Open the frontend folder, download the packages, and update the API endpoint in your code to match your computer's local IP address. Then build the app:

 
```bash
cd frontend
flutter pub get
flutter run
```

## Evaluation and matching

The system compares a newly captured feature vector ($A$) against the registered vectors ($B$) using the cosine similarity formula:
 
$$\text{Similarity}(A, B) = \frac{A \cdot B}{|A| |B|}$$

If the similarity score is ≥ **0.90**, the system considers it a valid match, pulls the animal's profile from the JSON file, and returns a 200 OK response. If the score is < **0.90**, it triggers an error alerting the user that the animal is not registered.
