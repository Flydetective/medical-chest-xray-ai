import requests
import os
import glob
import json

def test_api():
    port = os.getenv("API_PORT", "8000")
    url = f"http://127.0.0.1:{port}/predict"
    
    # metrics
    print(f"Testing API at {url}...")
    
    # Find a sample image
    image_dir = "data/images"
    images = glob.glob(os.path.join(image_dir, "*.png"))
    
    if not images:
        print("No images found to test.")
        return
        
    sample_image = images[0]
    print(f"Sending image: {sample_image}")
    
    try:
        with open(sample_image, 'rb') as f:
            files = {'file': f}
            response = requests.post(url, files=files)
            
        if response.status_code == 200:
            print("Success!")
            data = response.json()
            
            if "heatmap" in data and data["heatmap"]:
                import base64
                heatmap_data = base64.b64decode(data["heatmap"])
                with open("heatmap_test.png", "wb") as f:
                    f.write(heatmap_data)
                print("Saved heatmap to heatmap_test.png")
                data["heatmap"] = "<base64_hidden>"
                
            print(json.dumps(data, indent=2))
        else:
            print(f"Error: {response.status_code}")
            print(response.text)
            
    except Exception as e:
        print(f"Failed to connect: {e}")

if __name__ == "__main__":
    test_api()
