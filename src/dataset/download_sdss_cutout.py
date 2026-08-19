import requests
import os

def download_sdss_cutout(ra, dec, scale=0.396, width=128, height=128, band="r"):
    """
    Download SDSS image cutout using SkyServer
    """
    url = (
        "https://skyserver.sdss.org/dr16/SkyServerWS/ImgCutout/getjpeg"
        f"?ra={ra}&dec={dec}&scale={scale}&width={width}&height={height}&opt=&query=&bands={band}"
    )

    os.makedirs("data/raw", exist_ok=True)
    output_path = "data/raw/example_sdss.jpg"

    response = requests.get(url)
    if response.status_code != 200:
        print("Failed to download image")
        return

    with open(output_path, "wb") as f:
        f.write(response.content)

    print(f"Saved: {output_path}")


if __name__ == "__main__":
    # Guaranteed SDSS galaxy (inside footprint)
    download_sdss_cutout(
        ra=180.7903,
        dec=0.6336,
        band="r"
    )