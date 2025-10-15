# Intelligent Fault Detection System

Think of this like a **smart alarm system for machines** - it watches sensor data and alerts you when something goes wrong.

## What This Does
- **Watches 3 sensors**: Temperature, Vibration, and Electrical Current
- **Learns normal behavior** by training on good data
- **Spots problems** when sensors show unusual patterns
- **Shows you a dashboard** with real-time charts and alerts

## Step-by-Step Usage

### 1. **Setup** (One-time setup)
```bash
python -m venv .venv
. .venv/Scripts/Activate.ps1
pip install -r requirements.txt
```

### 2. **Train the System** (Teach it what's normal)
```bash
python -m src.train --steps 20000 --window 128 --save_dir artifacts
```
**What this does**: The system learns what normal sensor readings look like. It's like showing it 20,000 examples of "good" machine behavior.

### 3. **Run Live Monitoring** (Watch for problems)
```bash
python -m src.stream --window 128 --load_dir artifacts
```
**What this does**: Continuously monitors sensors and prints alerts like:
- `t=1500 score=2.456789 thresh=1.234567 -> ANOMALY | top=temperature`
- `t=1501 score=0.987654 thresh=1.234567 -> normal | top=current`

### 4. **Open the Dashboard** (Visual interface)
```bash
streamlit run app/streamlit_app.py
```
**What this does**: Opens a web page in your browser with:
- Real-time charts showing sensor data
- Anomaly detection scores
- Settings you can adjust (like sensitivity)

## What the Output Means

- **"normal"** = Everything looks fine
- **"ANOMALY"** = Something unusual detected
- **"score"** = How different from normal (higher = more unusual)
- **"thresh"** = The cutoff point for alerts
- **"top=channel"** = Which sensor is most affected

## In Simple Terms
1. **Train** = Show the system what good looks like
2. **Monitor** = Let it watch and alert you
3. **Dashboard** = See pretty charts and adjust settings

It's like having a smart assistant that never sleeps and watches your machines 24/7!

## Technical Components
- Data: `src/simulator.py`
- Preprocessing: `src/preprocess.py`
- Features: `src/features.py`
- Model: `src/model.py`
- Detector: `src/detector.py`
- Training: `src/train.py`
- Streaming: `src/stream.py`
- Dashboard: `app/streamlit_app.py`
