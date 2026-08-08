from flask import Flask, render_template, request
from ultralytics import YOLO
import os

app = Flask(__name__)

# Load YOLO model (downloads automatically the first time if needed)
model = YOLO("yolov8n.pt")

UPLOAD_FOLDER = "uploads"
OUTPUT_FOLDER = "static/output"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/detect", methods=["POST"])
def detect():

    if "image" not in request.files:
        return "No image uploaded"

    image = request.files["image"]

    if image.filename == "":
        return "No image selected"

    image_path = os.path.join(UPLOAD_FOLDER, image.filename)
    image.save(image_path)

    # Run YOLO
    results = model(image_path)

    output_path = os.path.join(OUTPUT_FOLDER, "result.jpg")
    results[0].save(filename=output_path)

    objects = []

    for box in results[0].boxes:
        cls = int(box.cls)
        objects.append(model.names[cls])

    return render_template(
        "index.html",
        result_image="output/result.jpg",
        objects=objects
    )


if __name__ == "__main__":
    app.run(debug=False)