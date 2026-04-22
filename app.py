from flask import Flask, request, jsonify, render_template
from ultralytics import YOLO
import cv2
import numpy as np
import base64
from flask_cors import CORS
from sklearn.cluster import KMeans

app = Flask(__name__)
CORS(app)


model = YOLO("model/best.pt")

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    files = request.files.getlist("images")
    results_out = []

    for file in files:
        # read image
        img_bytes = file.read()
        np_img = np.frombuffer(img_bytes, np.uint8)
        image = cv2.imdecode(np_img, cv2.IMREAD_COLOR)

        # ---------- YOLO inference ----------
        results = model.predict(image, imgsz=640, conf=0.1, verbose=False)
        r = results[0]

        # annotated image
        annotated = r.plot(labels=False, conf=False)
        scaled_output = cv2.resize(
            annotated,
            None,
            fx=5,
            fy=5,
            interpolation=cv2.INTER_LINEAR
        )

        # ---- extract plate text (YOUR LOGIC HERE) ----
                
        # ----------------------------
        # Extract predicted classes
        # ----------------------------
        result = results[0]  
        boxes = result.boxes.xyxy.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        
       
        def sort_plate_chars(chars):
            ys = np.array([c["cy"] for c in chars])
            heights = np.array([c["box"][3] - c["box"][1] for c in chars])

            y_spread = ys.max() - ys.min()

            # ---------- SINGLE LINE ----------
            if y_spread < 0.6 * heights.mean():
                chars_sorted = sorted(chars, key=lambda c: c["cx"])
                return ["".join(c["class"] for c in chars_sorted)]

            # ---------- MULTI LINE ----------
            kmeans = KMeans(n_clusters=2, n_init=10).fit(ys.reshape(-1, 1))
            labels = kmeans.labels_

            line1, line2 = [], []
            for c, lbl in zip(chars, labels):
                (line1 if lbl == 0 else line2).append(c)

            # ensure top line first
            if np.mean([c["cy"] for c in line1]) > np.mean([c["cy"] for c in line2]):
                line1, line2 = line2, line1

            line1 = sorted(line1, key=lambda c: c["cx"])
            line2 = sorted(line2, key=lambda c: c["cx"])

            return [
                "".join(c["class"] for c in line1),
                "".join(c["class"] for c in line2),
            ]
            
            
        # compute center points
        chars = []
        for box, cls in zip(boxes, classes):
            x1, y1, x2, y2 = box
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            chars.append({
                "box": box,
                "class": model.names[cls],
                "cx": cx,
                "cy": cy
            })
            
        # calling sorting function    
        plate_text = sort_plate_chars(chars)
        print(plate_text)

        # encode image → base64
        _, buffer = cv2.imencode(".jpg", scaled_output)
        img_base64 = base64.b64encode(buffer).decode("utf-8")

        results_out.append({
            "filename": file.filename,
            "plate": plate_text,
            "image": img_base64
        })

    return jsonify(results_out)



if __name__ == "__main__":
    app.run(debug=True, threaded=True, use_reloader=False)
