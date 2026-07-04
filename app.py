from flask import *
import views.adminbp, views.userbp
import os
import urllib.request
import gdown

MODEL_PATH = "Accident_model.pkl"

if not os.path.exists(MODEL_PATH):
    print("Downloading model...")
    gdown.download(
        "https://drive.google.com/uc?id=1DCsqomp2G2MD2izITOQtQ8PupVGQqz_d",
        MODEL_PATH,
        quiet=False
    )

app = Flask(__name__)

app.secret_key = "abc"
app.register_blueprint(views.adminbp.admin_bp)
app.register_blueprint(views.userbp.user_bp)

@app.route('/')
def home():
    return render_template("home.html")


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )