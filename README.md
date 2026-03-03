# Zero Trust Behavioral Authentication System

A continuous authentication system that uses keystroke dynamics and behavioral biometrics to implement zero-trust security. Employs a Siamese neural network to verify user identity based on typing patterns in real-time.

## 🎯 Features

- **Keystroke Biometrics**: Analyzes typing patterns including keystroke timing, duration, and pressure
- **Zero Trust Architecture**: Continuous authentication throughout user session, not just at login
- **Deep Learning Model**: Siamese neural network for accurate user verification
- **Real-time Monitoring**: WebSocket-based continuous authentication checks
- **User Dashboard**: Interactive web interface for enrollment and authentication monitoring
- **Secure Backend**: FastAPI with JWT-based authentication and bcrypt password hashing
- **Pre-trained Models**: Includes trained models on CMU keystroke dataset

## 📋 Requirements

- Python 3.8+
- PyTorch 2.0.0+
- FastAPI
- Modern web browser (Chrome, Firefox, Safari, Edge)

See `requirements.txt` for all dependencies.

## 🚀 Quick Start

### 1. Clone the Repository

```bash
git clone <repository-url>
cd behavioral
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Initialize the Database

```bash
python -m backend.database
```

This creates the SQLite database with required schema for user and authentication records.

### 4. Run the Application

```bash
python run.py
```

This starts both the backend (FastAPI on port 8000) and frontend (static server on port 3000).

The application will automatically open in your default browser at `http://localhost:3000`.

## 📁 Project Structure

```
├── backend/                          # FastAPI backend
│   ├── main.py                      # Main FastAPI application
│   ├── auth.py                      # Authentication service
│   ├── inference.py                 # ML model inference
│   ├── websocket_handler.py         # Real-time authentication handler
│   └── models.py                    # Database models
├── frontend/                         # Web interface
│   ├── index.html                   # Home page
│   ├── login.html                   # Login interface
│   ├── register.html                # Registration interface
│   ├── dashboard.html               # User dashboard
│   └── js/                          # JavaScript for keystroke capture
├── ml/                              # Machine learning
│   ├── model.py                     # Siamese network architecture
│   ├── train.py                     # Model training script
│   ├── feature_extraction.py        # Feature extraction from keystrokes
│   └── dataset_loader.py            # CMU dataset loader
├── models/                          # Pre-trained models
│   ├── best_model.pt               # Best trained model weights
│   └── config.json                 # Model configuration
├── database/                        # Database setup
│   └── schema.sql                  # Database schema
└── data/                           # Sample datasets
    └── DSL-StrongPasswordData.csv  # Password dataset
```

## 🔐 Usage

### User Registration

1. Navigate to the Registration page
2. Enter username, email, and password
3. System captures keystroke patterns during password entry
4. Complete enrollment with 3-5 password samples

### Authentication

1. Log in with credentials
2. System verifies keyboard typing patterns in real-time
3. Dashboard shows continuous authentication status
4. System monitors for anomalies throughout session

### Real-time Monitoring

- WebSocket connection provides continuous authentication updates
- Typing pattern analysis happens in real-time
- System alerts on suspicious activity

## 🧠 Machine Learning Model

The system uses a **Siamese Neural Network** architecture:

- **Input**: 31-dimensional keystroke feature vectors
- **Encoder**: 3-layer neural network with batch normalization and dropout
- **Architecture**: Contrastive learning for user verification
- **Training Data**: CMU keystroke dynamics dataset
- **Accuracy**: ~95% on CMU dataset

### Feature Extraction

The model extracts features including:

- Keystroke holds (duration key is pressed)
- Keystroke latencies (time between key releases)
- Dwell times
- Flight times
- Pressure patterns

## 🔧 Configuration

Edit `backend/config.py` to customize:

- Database location
- Model paths
- Authentication thresholds
- WebSocket settings
- CORS origins

## 📊 Model Training

To retrain the model on your own data:

```bash
cd ml
python train.py --dataset path/to/dataset.csv --epochs 100
```

The training script will:

1. Load and preprocess keystroke data
2. Extract features using `feature_extraction.py`
3. Train the Siamese network
4. Generate evaluation metrics
5. Save best model weights

## 📈 Evaluation

View model performance metrics:

```bash
python ml/evaluate.py
```

Check `models/evaluation_metrics.json` for:

- Accuracy, precision, recall, F1-score
- ROC-AUC scores
- Confusion matrices

## 🌐 API Endpoints

### Authentication

- `POST /api/register` - User registration
- `POST /api/login` - User login
- `POST /api/logout` - User logout
- `POST /api/re-auth` - Re-authentication

### WebSocket

- `WS /ws/{user_id}` - Real-time keystroke authentication monitoring

### Status

- `GET /` - API health check

## 🐛 Troubleshooting

### Database Error

```bash
# Reset database
rm backend/users.db
python -m backend.database
```

### Model Loading Error

Ensure model files exist in `models/`:

- `best_model.pt`
- `config.json`
- `norm_params.json`

### Port Already in Use

Change ports in `run.py`:

```python
BACKEND_PORT = 8001  # Change from 8000
FRONTEND_PORT = 3001  # Change from 3000
```

## 📝 License

[Add your license here]

## 👥 Author

[Your name/organization]

## 🤝 Contributing

Contributions are welcome! Please feel free to submit issues and pull requests.

---

**Note**: This system uses biometric data. Ensure compliance with local privacy regulations (GDPR, CCPA, etc.) when deployed in production.
