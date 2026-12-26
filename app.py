from flask import Flask, render_template, request
import base64
import cv2
import numpy as np

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024
MAX_IMAGE_BYTES = 1900 * 1024

def preprocess_image(upload):
    if not upload or not upload.filename:
        raise ValueError("Please select both signature images.")
    data = upload.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError("Each image must be smaller than 1.9 MB.")
    if not data:
        raise ValueError("The image is empty.")
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("Please upload valid PNG or JPEG images.")
    if image.shape[0] * image.shape[1] > 20_000_000:
        raise ValueError("Image dimensions are too large.")
    image = cv2.resize(image, (300, 150))
    _, binary_image = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY_INV)
    return binary_image

def extract_and_match_features(img1, img2):
    orb = cv2.ORB_create()
    kp1, des1 = orb.detectAndCompute(img1, None)
    kp2, des2 = orb.detectAndCompute(img2, None)
    if des1 is None or des2 is None:
        return kp1, kp2, []
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    return kp1, kp2, sorted(bf.match(des1, des2), key=lambda x: x.distance)

def image_uri(image):
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("Unable to render the comparison image.")
    return "data:image/png;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")

def compare_signatures(img1, img2, threshold=100):
    kp1, kp2, matches = extract_and_match_features(img1, img2)
    score = len(matches)
    if not kp1 or not kp2:
        match_result = "Insufficient features"
    else:
        match_result = "Match" if score > threshold else "Do Not Match"
    result = cv2.drawMatches(img1, kp1, img2, kp2, matches[:10], None,
                             flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    color = (0, 150, 0) if match_result == "Match" else (0, 0, 220)
    cv2.putText(result, match_result, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, color, 2, cv2.LINE_AA)
    return score, image_uri(result), match_result

def analyze_signature(binary_image):
    edges = cv2.Canny(binary_image, 50, 150, apertureSize=3)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    distances = [cv2.norm(contour[i] - contour[i - 1])
                 for contour in contours for i in range(1, len(contour))]
    widths = [cv2.boundingRect(contour)[2] for contour in contours]
    mean_distance = float(np.mean(distances)) if distances else 0.0
    mean_width = float(np.mean(widths)) if widths else 0.0
    overlay = cv2.cvtColor(binary_image, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(overlay, contours, -1, (0, 255, 0), 2)
    return round(mean_distance, 2), round(mean_width, 2), image_uri(overlay)

@app.after_request
def disable_sensitive_caching(response):
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response

@app.errorhandler(413)
def too_large(_error):
    return render_template("Upload.html", error="The combined upload must be under 4 MB."), 413

@app.route("/", methods=["GET", "POST"])
def upload_file():
    if request.method == "POST":
        try:
            img1 = preprocess_image(request.files.get("file1"))
            img2 = preprocess_image(request.files.get("file2"))
            score, match_uri, match_result = compare_signatures(img1, img2)
            distance1, width1, strokes1 = analyze_signature(img1)
            distance2, width2, strokes2 = analyze_signature(img2)
        except (ValueError, cv2.error) as exc:
            message = str(exc) if isinstance(exc, ValueError) else "Unable to process the images. Please try smaller PNG or JPEG files."
            return render_template("Upload.html", error=message), 400
        return render_template("result.html", score=score, match_result=match_result,
                               match_result_path=match_uri, velocity1=distance1,
                               pressure1=width1, strokes1_path=strokes1,
                               velocity2=distance2, pressure2=width2, strokes2_path=strokes2)
    return render_template("Upload.html")

@app.get("/health")
def health():
    return {"status": "ok", "opencv": cv2.__version__}

if __name__ == "__main__":
    app.run()
