# Knee Alignment Analysis Web Application

A Flask web application for automated knee X-ray analysis that detects anatomical landmarks and calculates alignment angles.

## Features

- Upload NIfTI format knee X-ray images (.nii or .nii.gz)
- Select left or right knee
- Real-time progress tracking during analysis
- Visualized results with detected landmarks
- Calculated alignment angles (FTA, JLCA, LDFA, MPTA)

## Setup Instructions

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Ensure Models are in Place**
   - Make sure all model files are in the `models/` folder:
     - `Femur_RNxt50_best.pth`
     - `Tibia_RNxt50_best.pth`
     - `Femur_Point_Detection_1.pth`
     - `Tibia_Point_Detection_1.pth`

3. **Run the Application**
   ```bash
   python app.py
   ```

4. **Access the Web Interface**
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

## Color Palette

The application uses the following color scheme:
- Primary Red: `#cf4500`
- Primary Blue: `#141249ff`
- Light Peach: `#fdccb4ff`
- Black: `#000000ff`
- White: `#ffffffff`

## Notes

- The application processes X-rays in the background using threading
- Uploaded files are automatically cleaned up after processing
- Results images are stored in `static/results/` directory
- Maximum file upload size is 100MB

