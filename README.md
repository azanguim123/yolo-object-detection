# 🚗 YOLOv8 Real-Time Object Detection Web App

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-orange?logo=data:image/png;base64,iVBORw0KGgo=)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red?logo=streamlit&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green?logo=opencv&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

> Real-time object detection system capable of detecting and counting **cars, people, and 80+ object classes** from images and live webcam streams — powered by YOLOv8 and deployed as an interactive web app.

---

## 📸 Demo

| Image Detection | Webcam Detection |
|---|---|
| ![Demo 1](assets/demo1.png) | ![Demo 2](assets/demo2.png) |

---

## 🎯 Features

- 🚀 **Real-time detection** with YOLOv8n (optimized for speed)
- 🎥 **Live webcam stream** with bounding boxes overlay
- 📷 **Image upload** detection
- 🔍 **Object filtering** — focus on specific classes (cars, persons, etc.)
- 📊 **Object counting** per class
- ⚡ **FPS monitoring** in real-time
- 💾 **Video recording** output
- 🌐 **Interactive web interface** via Streamlit

---

## 📈 Model Performance

| Metric | Value |
|--------|-------|
| Model | YOLOv8n (nano) |
| Dataset | COCO (80 classes) |
| mAP@50 | 37.3% |
| Parameters | 3.2M |
| FPS (CPU) | ~8–12 |
| FPS (GPU) | ~40–60 |

> The nano model was chosen to maximize **inference speed** while maintaining reasonable accuracy, suitable for real-time applications on standard hardware.

---

## 🧰 Tech Stack

| Tool | Role |
|------|------|
| [YOLOv8 (Ultralytics)](https://github.com/ultralytics/ultralytics) | Object detection model |
| [OpenCV](https://opencv.org/) | Video/image processing |
| [Streamlit](https://streamlit.io/) | Web interface |
| [PyTorch](https://pytorch.org/) | Deep learning backend |
| Python 3.10+ | Language |

---

## 📂 Project Structure

```
yolo-object-detection/
├── src/                  # Source modules
├── assets/               # Demo images and screenshots
├── streamlit_app.py      # Main Streamlit application
├── requirements.txt      # Python dependencies
├── .gitignore
└── README.md
```

---

## 🚀 Installation

```bash
# 1. Clone the repository
git clone https://github.com/azanguim123/yolo-object-detection.git
cd yolo-object-detection

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

> ⚠️ The YOLOv8 model weights (`yolov8n.pt`) will be **downloaded automatically** on first run via the `ultralytics` package. No manual download needed.

---

## ▶️ Run the App

```bash
streamlit run streamlit_app.py
```

Then open your browser at `http://localhost:8501`

---

## 💡 Use Cases

- 🚦 **Traffic monitoring** — count vehicles in real time
- 🔒 **Smart surveillance** — detect people in restricted areas
- 🚗 **Autonomous driving** — basic object perception pipeline
- 📹 **Video analytics** — batch processing of recorded footage

---

## 🔮 Future Improvements

- [ ] Custom dataset training on traffic signs (German road signs 🇩🇪)
- [ ] Model fine-tuning for improved accuracy on specific classes
- [ ] Docker containerization for easy deployment
- [ ] Cloud deployment (Streamlit Cloud / HuggingFace Spaces)
- [ ] Mobile-optimized version

---

## 👨‍💻 Author

**Larry Nelson Azanguim Ndongmo**

[![GitHub](https://img.shields.io/badge/GitHub-azanguim123-black?logo=github)](https://github.com/azanguim123)

---

## 📄 License

This project is licensed under the MIT License.