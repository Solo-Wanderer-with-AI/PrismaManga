import os
import requests

# Download to weights folder in root
model_dir = "weights"
if not os.path.exists(model_dir):
    os.makedirs(model_dir)

files = [
    ("colorization_deploy_v2.prototxt", "https://raw.githubusercontent.com/richzhang/colorization/caffe/models/colorization_deploy_v2.prototxt"),
    ("pts_in_hull.npy", "https://raw.githubusercontent.com/richzhang/colorization/caffe/resources/pts_in_hull.npy"),
    ("colorization_release_v2.caffemodel", "https://www.dropbox.com/s/dx0qvhhp5hbcx7z/colorization_release_v2.caffemodel?dl=1"),
    ("lbpcascade_animeface.xml", "https://raw.githubusercontent.com/nagadomi/lbpcascade_animeface/master/lbpcascade_animeface.xml")
]

for name, url in files:
    path = os.path.join(model_dir, name)
    if os.path.exists(path):
        print(f"{name} exists.")
        continue
        
    print(f"Downloading {name} from {url}...")
    try:
        r = requests.get(url, stream=True)
        r.raise_for_status()
        with open(path, 'wb') as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
        print(f"Success: {name}")
    except Exception as e:
        print(f"Failed to download {name}: {e}")

print("\n" + "="*50)
print("IMPORTANT: MANGA COLORIZATION V2 SETUP")
print("="*50)
print("To use the advanced Manga Colorization V2 model (GPU recommended),")
print("you must manually download the weights from Google Drive:")
print("\n1. Download 'generator.zip':")
print("   https://drive.google.com/file/d/1qmxUEKADkEM4iYLp1fpPLLKnfZ6tcF-t/view?usp=sharing")
print("\n2. Download 'extractor.pth':")
print("   https://drive.google.com/file/d/161oyQcYpdkVdw8gKz_MA8RD-Wtg9XDp3/view?usp=sharing")
print("\n3. Place both files in:")
print(f"   {os.path.abspath(os.path.join('backend', 'manga-colorization-v2', 'networks'))}")
print("\nIf these files are missing, the app will fallback to the older model.")
print("="*50 + "\n")
