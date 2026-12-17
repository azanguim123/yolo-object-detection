"""Command-line entry point.  Run from the project root:  python -m src.main"""
from src.image_detect import ImageDetector
from src.webcam import WebcamDetector


def main():
    print("=== YOLO Object Detection ===")
    print("1. Image detection")
    print("2. Webcam detection (ESC to quit, recording saved to outputs/output.mp4)")

    choice = input("Choose an option (1 or 2): ").strip()
    if choice == "1":
        ImageDetector().detect(input("Image path: ").strip())
    elif choice == "2":
        WebcamDetector().run()
    else:
        print("Invalid choice")


if __name__ == "__main__":
    main()
