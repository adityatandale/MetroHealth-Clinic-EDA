# MetroHealth Regional Hospitals
## Clinic Appointment Exploratory Data Analysis

**Internectual individual sprint · Week 1 · 15–21 December 2026**  
**Ticket:** `AIML-0002-W1-01`

## Project overview

This project performs exploratory data analysis (EDA) on the supplied historical outpatient clinic appointment dataset for MetroHealth Regional Hospitals.

The analysis establishes an initial operational baseline by calculating:
- Total appointments
- Total no-shows and overall no-show percentage
- Average wait time by department for completed appointments

## Project structure

```text
MetroHealth-Clinic-EDA/
├── datasets/
│   └── clinic_appointments.csv
├── analysis.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Dataset columns used

The supplied CSV contains 3,825 appointment records and 17 columns. This sprint's analysis uses:
- `status`: appointment outcome
- `department`: clinic department
- `wait_minutes`: patient waiting time in minutes

Other columns are retained in the CSV for possible future analysis, including booking channel, branch, patient type, reminders, insurance, and satisfaction.

## Requirements

- Python 3.9 or newer
- pip

## Setup

Open a terminal in the project root.

### 1. Create a virtual environment

```bash
python -m venv venv
```

### 2. Activate the environment

**Windows Command Prompt:**
```bat
venv\Scripts\activate
```

**Windows PowerShell:**
```powershell
.\venv\Scripts\Activate.ps1
```

**macOS/Linux:**
```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the analysis

The supplied dataset is already included in `datasets/clinic_appointments.csv`.

```bash
python analysis.py
```

## Expected outputs

The script prints:
- Total appointments
- Number of no-show appointments
- Overall no-show rate
- Average wait time by department for completed appointments

## Git workflow

Create the ticket branch:

```bash
git init
git checkout -b aiml-0002-w1-01
git add .
git commit -m "Add MetroHealth clinic appointment EDA"
```

After creating an empty GitHub repository, connect and push:

```bash
git remote add origin YOUR_GITHUB_REPOSITORY_URL
git push -u origin aiml-0002-w1-01
```

Open a pull request from `aiml-0002-w1-01` into `main` and submit the PR URL in the Internectual workspace ticket.

## Data privacy

Before pushing the dataset to GitHub, confirm that its sharing terms permit repository inclusion. Do not publish patient-identifiable or sensitive healthcare information in a public repository. If the dataset is restricted, keep it local and follow your organization's approved data-handling process.

## Dependencies

- pandas
- numpy
