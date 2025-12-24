# Knee Alignment Analysis Web Application

A Flask web application for automated knee X-ray analysis that detects anatomical landmarks and calculates alignment angles.

## Features

- Upload NIfTI format knee X-ray images (.nii or .nii.gz)
- Select left or right knee
- Visualized results with detected landmarks
- Calculated alignment angles (aFTA, JLCA, aLDFA, aMPTA)

## Setup Instructions

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Application**
   ```bash
   python app.py
   ```

3. **Access the Web Interface**
   - Open your browser and navigate to: `http://localhost:5000`

## Project Structure

```
KneeAlignment/
├── app.py                 # Main Flask application
├── Pipeline.py            # Analysis pipeline (updated for web use)
├── models/                # Model files directory
├── templates/             # HTML templates
│   ├── index.html        # Homepage
│   ├── loading.html      # Loading page
│   ├── results.html      # Results page
│   └── error.html        # Error page
├── static/
│   ├── css/
│   │   └── style.css     # Styling
│   └── results/          # Generated result images
├── uploads/               # Temporary uploaded files
└── requirements.txt      # Python dependencies
```

## Notes

- Maximum file upload size is 100MB



